//! Decode on GPU0: the dense half of every layer on the GPU, routed experts on the CPU.
//! Step for step the same math as model.rs's reference (`ref_step`), so the two can be compared per token.

use crate::gguf::GType;
use crate::gpu::{Arg, Buf, Gpu, Kernel};
use crate::hostcache::{Extent, HostCacheArena};
use crate::model::{Mat, Model, dot, matvec};
use crate::numerics::{round_bf16, silu};
use anyhow::{Context, Result, bail};

mod dspark;
mod looped;
mod prefill;
mod vision;
pub use dspark::DsparkGpu;
pub use vision::{VisionWeights, encode_image};
pub use prefill::PrefillBufs;
use std::collections::HashMap;

struct DMat {
    buf: Buf,
    scale: Option<Buf>,
    ty: GType,
    rows: usize,
    cols: usize,
    act_fp8: bool,
    /// Q8_0 repacked at upload: buf = int8 [rows][cols], scale = f16 [rows][cols/32] (coalesced 16-byte loads)
    q8r: bool,
    /// DSX_DENSE_Q6: requantized to 6 bits (q6.rs planes): buf = lo nibbles, q6 = (hi codes, sub-scales, super-scales)
    q6: Option<(Buf, Buf, Buf)>,
}

impl DMat {
    /// plane weights (q6 or Q5_K) at row r0: [lo, hi, sc, d] pointers and the (GEMV, f16 dequant) kernels
    fn planes(&self, r0: usize) -> ([u64; 4], &'static str, &'static str) {
        let (hi, sc, d) = self.q6.as_ref().unwrap();
        let k = self.cols;
        if self.ty == GType::Q5K {
            return ([self.buf.ptr + (r0 * k / 2) as u64, hi.ptr + (r0 * k / 8) as u64, sc.ptr + (r0 * k / 16) as u64, d.ptr + (r0 * k / 128 * 2) as u64], "gemv_q5p", "dequant_q5p_f16");
        }
        ([self.buf.ptr + (r0 * k / 2) as u64, hi.ptr + (r0 * k / 4) as u64, sc.ptr + (r0 * k / 16) as u64, d.ptr + (r0 * k / 256 * 2) as u64], "gemv_q6p", "dequant_q6p_f16")
    }

    /// (weight pointer, scale pointer, dequant type id) for rows starting at r0
    fn ptrs(&self, r0: usize) -> (u64, u64, i32) {
        if self.q8r {
            return (self.buf.ptr + (r0 * self.cols) as u64, self.scale.as_ref().unwrap().ptr + (r0 * (self.cols / 32) * 2) as u64, 1008);
        }
        let rb = self.ty.row_bytes(self.cols);
        // FP8: one scale row per 32 weight rows; FP4: one per weight row
        let srow = if self.ty == GType::Fp4 { r0 } else { r0 / 32 };
        let sp = self.scale.as_ref().map_or(0, |s| s.ptr + (srow * (self.cols / 32)) as u64);
        let id = if self.ty == GType::Fp8B32 { 1000 } else { self.ty as u32 as i32 };
        (self.buf.ptr + (r0 * rb) as u64, sp, id)
    }
}

/// Q8_0 blocks -> (int8 [rows][k], f16 bits [rows][k/32])
fn repack_q8(raw: &[u8], rows: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    let nb = k / 32;
    let mut qs = vec![0u8; rows * k];
    let mut d = vec![0u8; rows * nb * 2];
    for b in 0..rows * nb {
        let blk = &raw[b * 34..b * 34 + 34];
        d[2 * b..2 * b + 2].copy_from_slice(&blk[..2]);
        qs[b * 32..b * 32 + 32].copy_from_slice(&blk[2..]);
    }
    (qs, d)
}

struct DLayer {
    q_a: DMat,
    q_a_norm: Buf,
    q_b: DMat,
    kv: DMat,
    kv_norm: Buf,
    o_a: DMat,
    o_b: DMat,
    sinks: Buf,
    attn_norm: Buf,
    ffn_norm: Buf,
    comp_kv: Option<DMat>,
    comp_gate: Option<DMat>,
    comp_norm: Option<Buf>,
    idx_q_b: Option<DMat>,
    idx_proj: Option<DMat>,
    idx_k: Option<DMat>,
    idx_k_norm: Option<Buf>,
    hc_attn: (DMat, Buf, Buf), // fn (f16), scale, base
    hc_ffn: (DMat, Buf, Buf),
    gate_w: DMat,
    gate_bias: Buf,
    gate_bias_vl: Option<Buf>,
    sh_gate: DMat,
    sh_up: DMat,
    sh_down: DMat,
    engram_kv: Option<DMat>,
    engram_qk: Option<Buf>,
    // caches
    window: Buf,       // bf16 [W][hd]
    comp_cache: Option<Buf>, // bf16 [max/ratio][hd] (kv source layers)
    idx_cache: Option<Buf>,  // bf16 [max/ratio][idx_dim] (index-key owners)
    comp_state: Option<(Buf, Buf)>, // kv_state, score_state f32 [ratio][hd]
    n_comp: usize,
    n_idx: usize,
}

pub struct GpuModel<'m> {
    pub m: &'m Model,
    pub g: Gpu,
    k: HashMap<&'static str, Kernel>,
    layers: Vec<DLayer>,
    head: DMat,
    out_norm: Buf,
    freqs: (Buf, Buf),
    /// the GPU `with_placement_draft` set the DSpark stack's room aside on
    pub draft_gpu: i32,
    // work buffers (T = 1)
    h: Buf,
    x: Buf,
    a: Buf,
    qr: Buf,
    q: Buf,
    kvv: Buf,
    o: Buf,
    r: Buf,
    mix_a: Buf,
    mix_f: Buf,
    /// decode hc mixes on GPU0's par stream: partial sums, and the fork / join events
    hc_part: Buf,
    hc_fork: crate::gpu::Event,
    hc_join: crate::gpu::Event,
    /// DSX_PAR_ATTN fork / join (see attention)
    attn_fork: crate::gpu::Event,
    attn_join: crate::gpu::Event,
    par_attn: bool,
    tmp: Buf,
    tmp2: Buf,
    iq: Buf,
    iw: Buf,
    score: Buf,
    /// split-K attention partials [8 tokens][ATTN_SPLITS tiles][heads][head_dim + 2] f32
    attn_part: Buf,
    nvis: Buf,
    win_idx: Buf,
    comp_idx: Buf,
    logits: Buf,
    lat: Buf,
    actq: Buf,
    pub pos: usize,
    max_ctx: usize,
    comp_src: usize,
    idxk_src: usize,
    topk_rows: Vec<i32>,
    /// DSpark: layers whose input residual `step` copies aside (`capture_hidden`), and where to
    hid_layers: Vec<usize>,
    hid_buf: Option<Buf>,
    /// DSpark: a prompt pass's residuals of its last <= window rows per target layer ([layer][window][hc][dim]) and
    /// (first position, rows) of the last pass that wrote them
    hid_pre: Option<Buf>,
    pub hid_pre_span: (usize, usize),
    candidates: Vec<bool>,
    engram_hist: Vec<i64>,
    /// routed experts on the CPU pool (GSQ block types); None = reference matvec (FP4 checkpoint)
    cpu_moe: Option<crate::cpu::moe::CpuMoe>,
    /// seconds spent in CPU experts / everything else, for profiling
    pub t_experts: f64,
    /// experts resident on the main GPU / on the aux GPUs (each in its own context)
    exp0: Option<crate::experts::GpuExperts>,
    aux: Vec<Aux>,
    out0: Buf,
    /// per-token constants (window slots, visible compressed rows per ratio), uploaded once per token
    tokp: Buf,
    tokp_host: crate::gpu::HostBuf,
    topk: crate::topk::TopK,
    topk_scratch: Buf,
    keep: Buf,
    vector_index: bool,
    compact_index: Option<(Buf, Buf)>, // decode block IDs and (key, position) pairs
    topk_k: usize,
    bf16_index: bool,
    parallel_tail: bool,
    /// sync-free expert handoff (GGUF models): mapped exchange buffer, CPU worker thread, sequence base
    xch: Option<&'static crate::handoff::Xch>,
    worker: Option<crate::handoff::CpuWorker>,
    arena: Option<&'static crate::experts::Arena>,
    /// adaptive residency (the main GPU's store and fast-linked aux stores): replacements started per token per store
    /// (DSX_ADAPT, default 8; 0 = static placement)
    adapt: usize,
    pub adapt_swaps: usize,
    pub adapt_s: f64,
    /// on_cpu flag changes from adapt_step, applied after the token's sync (the CPU worker may still be running the token)
    adapt_flags: Vec<(usize, bool)>,
    /// automatic tiering (tier.rs): fixed-set stores take run-time moves; moves in flight ((layer, expert), prefetch slot)
    /// automatic tiering state when this model owns it (the first model of the process)
    tier: Option<&'static crate::tier::Tier>,
    tier_swap: bool,
    /// set after a failed run-time move: no further moves this run (tier_step_logged)
    tier_off: bool,
    /// the background thread; stopped and joined when the model is dropped
    tier_thread: Option<crate::tier::Thread>,
    tier_moves: Vec<((usize, usize), usize)>,
    pub tier_swaps: usize,
    /// decode tokens so far, and the layer whose expert kernels this token times (every tier::SAMPLE_EVERY tokens)
    tier_tokens: u64,
    tier_sample: Option<usize>,
    tev0: Option<[crate::gpu::Event; 2]>,
    /// the main GPU's waits in the sampled layer: before the CPU's experts, after them, after the aux GPUs'
    twait: Option<Vec<crate::gpu::Event>>,
    /// one-token Q8_0 GEMVs on gemv_q8r1 (DSX_Q8R1=0: gemv_q8r, for A/Bs)
    q8r1: bool,
    /// multi-token Q8_0 GEMVs (verify passes, drafts) on gemv_q8r4: with DSpark only (`draft` > 0), DSX_Q8R4=1/0 forces it
    q8r4: bool,
    /// one-token split-k GEMVs on the *_sk1 kernels (DSX_SK1=0: the generic ones, for A/Bs)
    sk1: bool,
    /// one-token deferred decode: injection + post-weights copy inside the combine launch (DSX_COMBINE_FUSED=0: separate)
    combine_fused: bool,
    /// one token: wo_a's rounding inside its GEMV, shared gate + up + swiglu in one launch (DSX_FUSE2=0: separate)
    fuse2: bool,
    /// one token: attention merge + inverse RoPE + fake FP8 in one launch (DSX_FUSE3=0: separate)
    fuse3: bool,
    qb_rope: bool,
    /// one token: the sublayers' closing hc_post inside o_b's GEMV and combine_post (DSX_FUSE4=1; off by default)
    fuse4: bool,
    post_attn_done: bool,
    post_ffn_done: bool,
    warned_nan: bool,
    /// DSX_ENGRAM_PERSIST=1: persistent threads gather the rows into eng_host (declared first: dropped before it)
    eng_gather: Option<crate::engram_gather::EngramGather>,
    /// pinned staging for this token's Engram rows ([engram layer][rows][dim] f32)
    eng_host: crate::gpu::HostBuf,
    /// DSX_ROUTE_BIAS=x: per-layer selection bonus x for GPU-resident experts ([layers][E] f32), off by default
    bonus: Option<Buf>,
    pub pb: Option<PrefillBufs>,
    /// > 0 while a verify pass runs: prefill's experts go through the decode handoff
    verify_t: usize,
    /// speculative verify passes: the state before the pass (rewound for rejected tokens) and each ratio-2 compressor
    /// layer's per-token kv / score rows from the pass ([layer][2][MAXT][hd] f32), for the carried half pair
    vsnap: Option<Snapshot>,
    vrows: Option<Buf>,
    vpass: Option<(usize, usize, Vec<(usize, usize)>)>, // (first position, tokens, counters after the pass)
    /// DSX_PREGATE=1 (decode statistics): layer L+1's router applied to layer L's expert input, top-8 per layer, next to
    /// the actual top-6 ([layer][16] i32: 8 predicted, 6 actual); counted per token into pregate_stats
    pregate: Option<Buf>,
    /// [picks, predicted in top-6, predicted in top-8, CPU picks, CPU picks predicted in top-8]
    pub pregate_stats: [u64; 5],
    /// DSX_DEFER: each layer's ffn output mix (post, 4 f32) by layer parity, so its deferred experts can enter the
    /// residual with their own layer's weights one layer later
    dpost: Buf,
    /// image spans of the current prompt: (first position, span rows [len][dim] f32)
    pub images: Vec<(usize, Vec<f32>)>,
    /// image rows of the chunk being prefilled, chunk-local [lo, hi)
    img_rows: Vec<(usize, usize)>,
    skip_experts: bool,
    prof_host: bool,
    /// the exchange's address in the main GPU's context
    xch_dev: u64,
    /// the main GPU's host -> device GB/s (weighs its share of prefill's streamed experts against streaming aux GPUs)
    main_gbs: f64,
    seq_base: u32,
    pub n_routed: [usize; 3], // routed expert evaluations served by the main GPU, the aux GPUs, the CPU
    /// DSX_EVPROF=1: timed events per decode layer on the main GPU ([layer][EV_N]) and each aux GPU; ms sums per stage
    ev0: Vec<crate::gpu::Event>,
    pub evprof: Option<std::collections::BTreeMap<&'static str, f64>>,
    spin_wait: bool,
    /// DSX_PROF=1: seconds per section (synchronizing after each), summed over steps
    pub prof: Option<std::collections::BTreeMap<&'static str, f64>>,
    /// the loop adapter (`--loop`): its weights, rings and row buffers; None runs every layer once
    lp: Option<looped::GpuLoop>,
    /// the visit being enqueued: its index in the token's walk, its pass and its LoRA
    cur_visit: usize,
    cur_pass: usize,
    cur_lora: Option<looped::LoraPtrs>,
}

/// A GPU besides the main one, holding routed experts only: decode experts through the exchange, its share of
/// prefill on shipped activations.
struct Aux {
    g: Gpu,
    exp: crate::experts::GpuExperts,
    pre: Option<prefill::AuxPrefill>,
    /// the exchange's address in this GPU's context
    xdev: u64,
    /// replacements at run time like the main GPU's store (its host link is at least half as fast as the main one's;
    /// slower links keep a static hot set)
    adaptive: bool,
    /// DSX_EVPROF: [layer][4] timed events
    ev: Vec<crate::gpu::Event>,
    /// tiering: timed events around one sampled layer's experts
    tev: Option<[crate::gpu::Event; 2]>,
}

/// A visible GPU as placement sees it.
#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub ordinal: i32,
    pub name: String,
    pub total: usize,
    /// host -> device GB/s from pinned memory (the link: x16 vs x4)
    pub h2d_gbs: f64,
}

/// Every visible GPU (DSX_GPUS="0,2" limits them): memory and measured host -> device bandwidth.
pub fn probe_gpus() -> Result<Vec<GpuInfo>> {
    let only: Option<Vec<i32>> = std::env::var("DSX_GPUS").ok().map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect());
    let ords: Vec<i32> = (0..Gpu::count()?).filter(|i| only.as_ref().is_none_or(|o| o.contains(i))).collect();
    crate::gpu::pick_kernels(&ords)?;
    let gs: Vec<Gpu> = ords.iter().map(|&o| Gpu::new(o)).collect::<Result<_>>()?;
    let Some(g0) = gs.first() else { bail!("no CUDA devices") };
    g0.bind();
    let stage = crate::gpu::HostBuf::new(64 << 20)?;
    gs.iter().map(|g| Ok(GpuInfo { ordinal: g.ordinal, name: g.name.clone(), total: g.mem_info()?.1, h2d_gbs: g.h2d_gbs(&stage)? })).collect()
}

/// The main GPU (dense weights, KV, prefill, the expert cache that swaps): the best host link, within 15%, then
/// the most memory. DSX_MAIN_GPU=<ordinal> picks one (for comparisons: a GPU with faster memory but a slower host link).
pub fn pick_main(gpus: &[GpuInfo]) -> i32 {
    if let Some(o) = std::env::var("DSX_MAIN_GPU").ok().and_then(|v| v.trim().parse::<i32>().ok()) {
        if gpus.iter().any(|g| g.ordinal == o) {
            return o;
        }
        eprintln!("DSX_MAIN_GPU={o}: no such GPU, picking by host link");
    }
    let best = gpus.iter().map(|g| g.h2d_gbs).fold(0.0, f64::max);
    gpus.iter().filter(|g| g.h2d_gbs >= 0.85 * best).max_by_key(|g| g.total).map_or(0, |g| g.ordinal)
}

/// Where routed experts live besides the CPU.
#[derive(Clone, Debug)]
pub struct Placement {
    /// < 0: everything the main GPU has free after the dense half, caches and prefill buffers, minus `-gpu0_gb` GB
    /// of headroom
    pub gpu0_gb: f64,
    /// per aux GPU (every visible GPU but the main one); < 0: its free memory minus that headroom; 0 = no aux GPUs
    pub aux_gb: f64,
    /// CPU experts copied into a hugepage RAM arena (the rest stay in the mmapped file)
    pub arena_gb: f64,
    /// prefill chunk (tokens per pass); 0 = no prefill buffers
    pub prefill_chunk: usize,
    /// expert hotness ranking (rank.json: [[layer, expert, tokens], ...] hottest first); GPUs take the hottest,
    /// then the arena, the coldest stay in the file. None = layer-major round robin.
    pub rank: Option<std::path::PathBuf>,
}

pub const KERNELS: &[&str] = &[
    "indexer_compact", "indexer_compact_vec", "indexer_score_vec",
    "gemv_q8_0", "gemv_f16", "gemv_f32", "rmsnorm", "round_bf16", "rope", "fake_fp8", "fake_fp4", "hc_mixes", "hc_pre",
    "hc_post", "sparse_attn", "sparse_attn_tile", "sparse_attn_merge", "store_bf16", "indexer_score", "indexer_score_bf16", "indexer_score_bf16_parallel", "compress_pool", "router_topk", "swiglu", "add_inplace",
    "engram_gate", "scale_bf16", "gemv_fp8b32", "gemv_fp8b32_o", "gemv_fp4", "dsp_argmax_add", "gemv_fp4_sel", "dsp_moe_sum", "dsp_gather_bf16", "dsp_count", "gemv_bf16", "fake_fp8_copy", "gemv_q2_0", "gemv_ptq1_0", "gemv_q3_k", "publish_route", "combine_experts", "spin_wait", "rope_pos", "compress_pairs", "gather_f16", "swiglu_rows_f16", "scatter_add", "engram_gate_t", "dequant_f16", "dequant_f16_iq8", "dequant_t16_f16", "t16_pre", "t16_post", "to_f16", "ring_scatter", "pack_f16", "gemv_q8r", "gemv_q8r4", "hc_dots", "hc_dots_t", "hc_finish", "hc_finish_w", "gemv_q8g", "hc_pre_mb", "hc_post_mb", "to_bf16", "gemv_q8r_sk", "gemv_f16_sk", "gemv_bf16_sk", "gemv_f32_sk", "hc_part", "hc_reduce", "gemv_q6p", "dequant_q6p_f16", "gemv_q5p", "dequant_q5p_f16", "gemv_q6g4", "gemv_q6g8", "gemv_q6s8", "gemv_q5p4",
    "fwht_rows_f16", "hc_reduce_finish", "kv_norm_rope_store", "add_noise_rows", "hc_add_post", "hc_pre_norm", "router_publish", "gemv_q8r1", "gemv_bf16_sk1", "gemv_f16_sk1", "gemv_q8r_sk1", "combine_post", "gemv_q8g_bf", "gemv_q8r_gu", "sparse_attn_merge_rf", "gemv_q8r1_rope", "gemv_q8r1_post", "vit_rmsnorm", "vit_bias_add", "vit_rope_split", "vit_softmax", "vit_heads_merge", "vit_swiglu", "vit_unfold3", "vit_gelu_bias", "vit_to_bf16",
    "lora_down", "lora_up", "loop_entry_z", "loop_entry_out", "loop_cd",
];

fn f32buf(g: &Gpu, v: &[f32]) -> Result<Buf> {
    g.upload(v)
}

// Decode runs on the selected main GPU, regardless of the auxiliary cards.
fn decode_bf16_enabled(setting: Option<&str>, pre_sm80: bool) -> bool {
    match setting {
        Some("1") if pre_sm80 => {
            eprintln!("DSX_INDEXER_BF16=1 requires SM80+, using standard decode scoring");
            false
        }
        None | Some("" | "auto" | "1") => !pre_sm80,
        Some("0") => false,
        Some(_) => {
            eprintln!("Expected DSX_INDEXER_BF16=0, 1 or auto, using standard decode scoring");
            false
        }
    }
}

#[test]
fn decode_bf16_selection() {
    for old_gpu in [true, false] {
        for setting in [Some("0"), Some("invalid")] {
            assert!(!decode_bf16_enabled(setting, old_gpu));
        }
        for setting in [None, Some(""), Some("auto"), Some("1")] {
            assert_eq!(decode_bf16_enabled(setting, old_gpu), !old_gpu);
        }
    }
}

impl<'m> GpuModel<'m> {
    pub fn new(m: &'m Model, ordinal: i32, max_ctx: usize) -> Result<GpuModel<'m>> {
        Self::with_placement(m, ordinal, max_ctx, Placement { gpu0_gb: 0.0, aux_gb: 0.0, arena_gb: 0.0, prefill_chunk: 0, rank: None })
    }

    /// `ordinal` < 0: pick the main GPU by measurement (pick_main); every other GPU becomes an aux expert store
    /// unless `pl.aux_gb` is 0.
    pub fn with_placement(m: &'m Model, ordinal: i32, max_ctx: usize, pl: Placement) -> Result<GpuModel<'m>> {
        Self::with_placement_draft(m, ordinal, max_ctx, pl, 0)
    }

    /// `with_placement`, leaving `draft` bytes for the DSpark stack on one GPU before experts fill them: the aux GPU
    /// with the most expert room when the stack takes at most a quarter of it (an aux GPU holds colder experts than
    /// the main one, and the draft then runs beside the main GPU instead of taking its memory), else the main GPU.
    /// DSX_DSPARK_GPU=<ordinal> picks one. The choice is `draft_gpu`.
    pub fn with_placement_draft(m: &'m Model, ordinal: i32, max_ctx: usize, pl: Placement, draft: usize) -> Result<GpuModel<'m>> {
        let probe = if ordinal < 0 || pl.aux_gb != 0.0 { probe_gpus()? } else { vec![] };
        let ordinal = if ordinal >= 0 { ordinal } else { pick_main(&probe) };
        if probe.len() > 1 {
            for p in &probe {
                eprintln!("GPU{} {}: {:.1} GB, host link {:.1} GB/s{}", p.ordinal, p.name, p.total as f64 / 1e9, p.h2d_gbs, if p.ordinal == ordinal { " (main)" } else { "" });
            }
        }
        let g = Gpu::new(ordinal)?;
        let mut k = HashMap::new();
        for &n in KERNELS {
            k.insert(n, g.kernel(n)?);
        }
        prefill::load_optional_kernels(&g, &mut k)?;
        let c = &m.cfg;
        // The producer and every consumer must use the same position space.
        let compact_index = if std::env::var("DSX_INDEXER_COMPACT").as_deref() == Ok("1")
            && max_ctx > crate::topk::CHUNK
            && (c.idx_heads, c.idx_dim, c.cand_block, c.cand_blocks, c.idx_topk) == (32, 128, 8, crate::topk::CHUNK / 8, 512)
            && c.index_sources.contains(&c.cand_layer)
            && c.index_sources.iter().filter(|&&i| i >= c.cand_layer).all(|&i| m.layers.get(i).is_some_and(|l| l.ratio == 1))
        {
            Some((g.alloc(c.cand_blocks * 4)?, g.alloc(crate::topk::CHUNK * 8)?))
        } else {
            None
        };
        let dense_q6 = std::env::var_os("DSX_DENSE_Q6").is_some();
        let up = |w: &Mat| -> Result<DMat> {
            if w.ty == GType::Q8_0 && dense_q6 && w.cols % 256 == 0 {
                // decode the Q8_0 rows, requantize to 6 bits (ggml's Q6_K algorithm), upload as planes
                let (rows, k) = (w.rows, w.cols);
                let (mut lo, mut hi, mut sc, mut d) = (vec![0u8; rows * k / 2], vec![0u8; rows * k / 4], vec![0i8; rows * k / 16], vec![0u16; rows * k / 256]);
                use rayon::prelude::*;
                lo.par_chunks_mut(k / 2).zip(hi.par_chunks_mut(k / 4)).zip(sc.par_chunks_mut(k / 16)).zip(d.par_chunks_mut(k / 256)).enumerate().for_each(|(r, (((lo, hi), sc), d))| {
                    let mut x = vec![0f32; k];
                    w.dequant(r, &mut x);
                    crate::q6::quantize_row(&x, lo, hi, sc, d);
                });
                return Ok(DMat { buf: g.upload(&lo)?, scale: None, ty: w.ty, rows, cols: k, act_fp8: w.act_fp8, q8r: false, q6: Some((g.upload(&hi)?, g.upload(&sc)?, g.upload(&d)?)) });
            }
            if w.ty == GType::Q6K {
                // llama.cpp Q6_K (e.g. Unsloth's attention / head): the same codes, scales and d in the q6 planes, exact
                let (rows, k) = (w.rows, w.cols);
                let (mut lo, mut hi, mut sc, mut d) = (vec![0u8; rows * k / 2], vec![0u8; rows * k / 4], vec![0i8; rows * k / 16], vec![0u16; rows * k / 256]);
                use rayon::prelude::*;
                lo.par_chunks_mut(k / 2).zip(hi.par_chunks_mut(k / 4)).zip(sc.par_chunks_mut(k / 16)).zip(d.par_chunks_mut(k / 256)).enumerate().for_each(|(r, (((lo, hi), sc), d))| {
                    crate::q6::from_q6k_row(w.row(r), lo, hi, sc, d);
                });
                return Ok(DMat { buf: g.upload(&lo)?, scale: None, ty: w.ty, rows, cols: k, act_fp8: w.act_fp8, q8r: false, q6: Some((g.upload(&hi)?, g.upload(&sc)?, g.upload(&d)?)) });
            }
            if w.ty == GType::Q5K {
                // llama.cpp Q5_K (shared experts in some layers): exact 5-bit planes (q6.rs from_q5k_row)
                let (rows, k) = (w.rows, w.cols);
                let (mut lo, mut hb, mut sm, mut dd) = (vec![0u8; rows * k / 2], vec![0u8; rows * k / 8], vec![0u8; rows * k / 16], vec![0u16; rows * k / 128]);
                use rayon::prelude::*;
                lo.par_chunks_mut(k / 2).zip(hb.par_chunks_mut(k / 8)).zip(sm.par_chunks_mut(k / 16)).zip(dd.par_chunks_mut(k / 128)).enumerate().for_each(|(r, (((lo, hb), sm), dd))| {
                    crate::q6::from_q5k_row(w.row(r), lo, hb, sm, dd);
                });
                return Ok(DMat { buf: g.upload(&lo)?, scale: None, ty: w.ty, rows, cols: k, act_fp8: false, q8r: false, q6: Some((g.upload(&hb)?, g.upload(&sm)?, g.upload(&dd)?)) });
            }
            if w.ty == GType::Q8_0 {
                let (qs, d) = repack_q8(w.bytes(), w.rows, w.cols);
                return Ok(DMat { buf: g.upload(&qs)?, scale: Some(g.upload(&d)?), ty: w.ty, rows: w.rows, cols: w.cols, act_fp8: w.act_fp8, q8r: true, q6: None });
            }
            let scale = if w.scale_bytes().is_empty() { None } else { Some(g.upload(w.scale_bytes())?) };
            Ok(DMat { buf: g.upload(w.bytes())?, scale, ty: w.ty, rows: w.rows, cols: w.cols, act_fp8: w.act_fp8, q8r: false, q6: None })
        };
        let upo = |w: &Option<Mat>| -> Result<Option<DMat>> { w.as_ref().map(up).transpose() };
        // DSX_ENGRAM_FP8=1: an F16 engram wkv goes up as FP8 + 32x32 E8M0 scales (the checkpoint's layout), half the
        // bytes for its bandwidth-bound decode GEMV; only when the conversion is exact (the F16 came from that FP8)
        let engram_fp8 = std::env::var("DSX_ENGRAM_FP8").is_ok_and(|v| v == "1");
        let up_engram = |w: &Option<Mat>| -> Result<Option<DMat>> {
            let Some(w) = w else { return Ok(None) };
            if engram_fp8 && w.ty == GType::F16 {
                let h: &[half::f16] = unsafe { std::slice::from_raw_parts(w.bytes().as_ptr().cast(), w.rows * w.cols) };
                if let Some((q, sc)) = crate::numerics::f16_to_fp8b32(h, w.rows, w.cols) {
                    eprintln!("engram: {} as FP8 (exact), {:.0} MB", w.name, (q.len() + sc.len()) as f64 / 1e6);
                    return Ok(Some(DMat { buf: g.upload(&q)?, scale: Some(g.upload(&sc)?), ty: GType::Fp8B32, rows: w.rows, cols: w.cols, act_fp8: w.act_fp8, q8r: false, q6: None }));
                }
                eprintln!("engram: {} is not exact FP8, kept F16", w.name);
            }
            up(w).map(Some)
        };
        let upv = |v: &Option<Vec<f32>>| -> Result<Option<Buf>> { v.as_ref().map(|v| f32buf(&g, v)).transpose() };
        let f32mat = |v: &[f32], rows: usize| -> Result<DMat> {
            Ok(DMat { buf: g.upload(v)?, scale: None, ty: GType::F32, rows, cols: v.len() / rows, act_fp8: false, q8r: false, q6: None })
        };
        let bf16mat = |v: &[f32], rows: usize| -> Result<DMat> {
            let h: Vec<half::bf16> = v.iter().map(|&x| half::bf16::from_f32(x)).collect();
            debug_assert!(v.iter().zip(&h).all(|(a, b)| b.to_f32() == *a), "router weights are not exact bf16");
            Ok(DMat { buf: g.upload(&h)?, scale: None, ty: GType::BF16, rows, cols: v.len() / rows, act_fp8: false, q8r: false, q6: None })
        };
        let f16mat = f32mat; // hc fn matrices: kept f32 (exact for both F16 GGUF and F32 checkpoint values)
        let bf16zeros = |n: usize| g.alloc_zeroed(n * 2);
        let mut layers = vec![];
        for l in &m.layers {
            let ratio = l.ratio.max(1);
            let is_src = c.kv_sources.contains(&l.id);
            layers.push(DLayer {
                q_a: up(&l.q_a)?,
                q_a_norm: f32buf(&g, &l.q_a_norm)?,
                q_b: up(&l.q_b)?,
                kv: up(&l.kv)?,
                kv_norm: f32buf(&g, &l.kv_norm)?,
                o_a: up(&l.o_a)?,
                o_b: up(&l.o_b)?,
                sinks: f32buf(&g, &l.sinks)?,
                attn_norm: f32buf(&g, &l.attn_norm)?,
                ffn_norm: f32buf(&g, &l.ffn_norm)?,
                comp_kv: upo(&l.comp_kv)?,
                comp_gate: upo(&l.comp_gate)?,
                comp_norm: upv(&l.comp_norm)?,
                idx_q_b: upo(&l.idx_q_b)?,
                idx_proj: upo(&l.idx_proj)?,
                idx_k: upo(&l.idx_k)?,
                idx_k_norm: upv(&l.idx_k_norm)?,
                // the hc fn matrices are F16 in the GGUF; the reference keeps them as f32 copies of those f16 values
                hc_attn: (f16mat(&l.hc_attn_fn, 24)?, f32buf(&g, &l.hc_attn_scale)?, f32buf(&g, &l.hc_attn_base)?),
                hc_ffn: (f16mat(&l.hc_ffn_fn, 24)?, f32buf(&g, &l.hc_ffn_scale)?, f32buf(&g, &l.hc_ffn_base)?),
                gate_w: bf16mat(&l.gate_w, c.n_experts)?,
                gate_bias: f32buf(&g, &l.gate_bias)?,
                gate_bias_vl: l.gate_bias_vl.as_ref().map(|b| f32buf(&g, b)).transpose()?,
                sh_gate: up(&l.sh_gate)?,
                sh_up: up(&l.sh_up)?,
                sh_down: up(&l.sh_down)?,
                engram_kv: up_engram(&l.engram_kv)?,
                engram_qk: upv(&l.engram_qk)?,
                window: bf16zeros(c.window * c.head_dim)?,
                comp_cache: if is_src { Some(bf16zeros(max_ctx / ratio * c.head_dim)?) } else { None },
                idx_cache: if is_src { Some(bf16zeros(max_ctx / ratio * c.idx_dim)?) } else { None },
                comp_state: if is_src && ratio > 1 {
                    Some((g.alloc_zeroed(ratio * c.head_dim * 4)?, g.alloc_zeroed(ratio * c.head_dim * 4)?))
                } else {
                    None
                },
                n_comp: 0,
                n_idx: 0,
            });
        }
        let d = c.dim;
        let fz = |n: usize| g.alloc_zeroed(n * 4);
        let gm = GpuModel {
            head: up(&m.head)?,
            out_norm: f32buf(&g, &m.out_norm)?,
            freqs: (f32buf(&g, &m.ropes.0.freqs)?, f32buf(&g, &m.ropes.1.freqs)?),
            h: fz(c.hc * d)?,
            x: fz(d)?,
            a: fz(d)?,
            qr: fz(c.q_lora)?,
            q: fz(c.n_heads * c.head_dim)?,
            kvv: fz(c.head_dim)?,
            o: fz(c.n_heads * c.head_dim)?,
            r: fz(c.o_groups * c.o_lora)?,
            mix_a: fz(24)?,
            mix_f: fz(24)?,
            hc_part: fz(25 * 8)?,
            hc_fork: g.event()?,
            hc_join: g.event()?,
            attn_fork: g.event()?,
            attn_join: g.event()?,
            // window 34: +0.04 ms/token (36.01 -> 36.05 tok/s teacher-forced), under the 0.1 ms bar: opt-in
            par_attn: std::env::var("DSX_PAR_ATTN").is_ok_and(|v| v == "1"),
            tmp: fz(1 << 18)?,
            tmp2: fz(32768)?,
            iq: fz(c.idx_heads * c.idx_dim)?,
            iw: fz(c.idx_heads)?,
            score: fz(max_ctx)?,
            attn_part: fz(8 * ATTN_SPLITS * c.n_heads * (c.head_dim + 2))?,
            nvis: g.alloc_zeroed(4 * 8)?,
            win_idx: g.alloc_zeroed(4 * c.window)?,
            comp_idx: g.alloc_zeroed(4 * c.idx_topk)?,
            logits: fz(c.vocab)?,
            lat: fz(c.head_dim)?,
            actq: fz(8 * 32768)?,
            out0: fz(crate::handoff::MAXT * c.dim)?, // [t][dim]: verify passes run up to MAXT tokens
            tokp: g.alloc_zeroed(4 * 256)?,
            tokp_host: crate::gpu::HostBuf::new(1 << 20)?,
            topk: crate::topk::TopK::new(&g)?,
            // shared by decode (1 row) and the prefill indexer (up to prefill::SUB rows per pass)
            topk_scratch: g.alloc_zeroed(crate::topk::TopK::topk_scratch(max_ctx, c.idx_topk, prefill::SUB).max(crate::topk::TopK::blocks_scratch(max_ctx, c.cand_block, c.cand_blocks, prefill::SUB)).max(64))?,
            vector_index: std::env::var("DSX_INDEXER_VEC").as_deref() == Ok("1"),
            compact_index,
            keep: g.alloc_zeroed(max_ctx / c.cand_block + 64)?,
            topk_k: 0,
            parallel_tail: std::env::var("DSX_INDEXER_PARALLEL_TAIL").as_deref() == Ok("1"),
            bf16_index: decode_bf16_enabled(std::env::var("DSX_INDEXER_BF16").ok().as_deref(), g.is_pre_sm80()),
            xch: None,
            worker: None,
            arena: None,
            adapt: std::env::var("DSX_ADAPT").ok().and_then(|v| v.parse().ok()).unwrap_or(8),
            adapt_swaps: 0,
            adapt_s: 0.0,
            adapt_flags: vec![],
            tier: None,
            tier_swap: false,
            tier_off: false,
            tier_thread: None,
            tier_moves: vec![],
            tier_swaps: 0,
            tier_tokens: 0,
            tier_sample: None,
            tev0: None,
            twait: None,
            q8r1: std::env::var("DSX_Q8R1").map_or(true, |v| v != "0"),
            q8r4: std::env::var("DSX_Q8R4").map_or(draft > 0, |v| v != "0"),
            sk1: std::env::var("DSX_SK1").map_or(true, |v| v != "0"),
            combine_fused: std::env::var("DSX_COMBINE_FUSED").map_or(true, |v| v != "0"),
            fuse2: std::env::var("DSX_FUSE2").map_or(true, |v| v != "0"),
            fuse3: std::env::var("DSX_FUSE3").map_or(true, |v| v != "0"),
            qb_rope: std::env::var("DSX_QB_ROPE").is_ok_and(|v| v == "1"),
            // window 34: 36.05 -> 36.03 tok/s teacher-forced (no gain): opt-in
            fuse4: std::env::var("DSX_FUSE4").is_ok_and(|v| v == "1"),
            post_attn_done: false,
            post_ffn_done: false,
            warned_nan: false,
            eng_gather: None,
            eng_host: crate::gpu::HostBuf::new(4 << 20)?,
            bonus: None,
            pb: None,
            verify_t: 0,
            vsnap: None,
            vrows: None,
            vpass: None,
            pregate: if std::env::var_os("DSX_PREGATE").is_some() { Some(g.alloc_zeroed(c.n_layers * 16 * 4 + 4096)?) } else { None },
            pregate_stats: [0; 5],
            dpost: g.alloc_zeroed(64)?,
            images: Vec::new(),
            img_rows: Vec::new(),
            skip_experts: std::env::var_os("DSX_SKIP_EXPERTS").is_some(),
            prof_host: std::env::var("DSX_PROF").is_ok_and(|v| v == "host"),
            xch_dev: 0,
            main_gbs: probe.iter().find(|p| p.ordinal == ordinal).map_or(1.0, |p| p.h2d_gbs),
            seq_base: 0,
            layers,
            k,
            g,
            m,
            pos: 0,
            max_ctx,
            comp_src: usize::MAX,
            idxk_src: usize::MAX,
            topk_rows: vec![],
            hid_layers: vec![],
            hid_buf: None,
            hid_pre: None,
            hid_pre_span: (0, 0),
            candidates: vec![],
            engram_hist: vec![],
            cpu_moe: if matches!(m.src, crate::model::Source::Gguf(_)) {
                let topo = crate::cpu::pool::topology(); // first use: before this thread pins itself
                crate::cpu::pool::pin_to(topo.main); // the caller spins too; keep it off the workers' cores
                Some(crate::cpu::moe::CpuMoe::new(crate::cpu::pool::Pool::new(
                    &topo.sync_pool(),
                    std::time::Duration::from_millis(200),
                )))
            } else {
                None
            },
            t_experts: 0.0,
            exp0: None,
            aux: vec![],
            draft_gpu: -1,
            n_routed: [0; 3],
            ev0: vec![],
            evprof: None,
            spin_wait: std::env::var_os("DSX_SPIN_WAIT").is_some(),
            prof: std::env::var_os("DSX_PROF").map(|_| Default::default()),
            lp: None,
            cur_visit: 0,
            cur_pass: 0,
            cur_lora: None,
        };
        let mut gm = gm;
        if m.engram.is_some() && std::env::var("DSX_ENGRAM_PERSIST").is_ok_and(|v| v == "1") {
            let out = gm.eng_host.as_mut_slice::<f32>();
            gm.eng_gather = Some(crate::engram_gather::EngramGather::new(m, out, gm.prof.is_some())?);
            eprintln!("engram: rows gathered by persistent threads (layer 1's first)");
        }
        // the loop adapter's visits decide the prefill cone, so it comes first; its buffers, like prefill's, before the
        // experts take the rest of VRAM
        let lp = crate::looped::Loop::get().filter(|l| l.passes > 1);
        let visits = crate::looped::Loop::visits(lp, c.n_layers);
        if let Some(l) = lp {
            anyhow::ensure!(draft == 0, "--loop and DSpark (--dspark) together are not supported");
            let first = visits.iter().position(|&v| v == (l.core.0, 1)).expect("a pass 1");
            let rows = if pl.prefill_chunk > 0 { pl.prefill_chunk.min((visits.len() - first) * c.window).max(crate::handoff::MAXT) } else { 1 };
            gm.lp = Some(looped::GpuLoop::new(&gm.g, l, c, rows)?);
            let cone = gm.cone();
            if pl.prefill_chunk > 0 && pl.prefill_chunk < cone {
                eprintln!("loop: prompts longer than the prefill chunk ({}) need a chunk of at least {cone} tokens (--chunk)", pl.prefill_chunk);
            }
        }
        gm.pb = Some(PrefillBufs::new(&gm.g, m, pl.prefill_chunk, max_ctx, gm.cone())?);
        let mut gpu0_bytes = if pl.gpu0_gb < 0.0 {
            let (free, _) = gm.g.mem_info()?;
            free.saturating_sub((-pl.gpu0_gb * 1e9) as usize)
        } else {
            (pl.gpu0_gb * 1e9) as usize
        };
        // aux GPUs: every other probed GPU, each with its free memory minus headroom and its prefill buffers
        let mut aux_g: Vec<(Gpu, usize, bool, bool, f64)> = vec![]; // GPU, expert bytes, adaptive, streams prefill, link GB/s
        if pl.aux_gb != 0.0 {
            let main_bw = probe.iter().find(|p| p.ordinal == ordinal).map_or(0.0, |p| p.h2d_gbs);
            let others = probe.iter().filter(|p| p.ordinal != ordinal).count();
            if others > crate::handoff::MAX_AUX {
                eprintln!("{others} other GPUs: using the first {} (DSX_GPUS picks which)", crate::handoff::MAX_AUX);
            }
            for p in probe.iter().filter(|p| p.ordinal != ordinal).take(crate::handoff::MAX_AUX) {
                let ga = Gpu::new(p.ordinal)?;
                // a link at least half as fast as the main GPU's: the store swaps experts like the main one and takes a
                // share of prefill's streamed experts (DSX_AUX_ADAPTIVE=1/0 and DSX_AUX_STREAM=1/0 override each)
                let fast = p.h2d_gbs >= 0.5 * main_bw;
                let adaptive = std::env::var("DSX_AUX_ADAPTIVE").map_or(fast, |v| v == "1");
                let stream = pl.prefill_chunk > 0 && std::env::var("DSX_AUX_STREAM").map_or(fast, |v| v == "1");
                let pre1 = if pl.prefill_chunk > 0 { prefill::aux_prefill_bytes(c, pl.prefill_chunk, stream) } else { 0 };
                let (free, _) = ga.mem_info()?;
                let bytes = if pl.aux_gb < 0.0 { free.saturating_sub((-pl.aux_gb * 1e9) as usize + pre1) } else { ((pl.aux_gb * 1e9) as usize).min(free.saturating_sub(pre1)) };
                aux_g.push((ga, bytes, gm.adapt > 0 && adaptive, stream, p.h2d_gbs));
            }
            gm.g.bind();
            // swapping aux stores need RAM copies of their experts: when the arena cannot hold them, they would push
            // more than 5% of the expert bytes out to the file (prefill then streams those from the page cache, the CPU
            // computes them from there), so the stores keep fixed sets unless DSX_AUX_ADAPTIVE=1 asks otherwise
            let swap_bytes: usize = aux_g.iter().filter(|a| a.2).map(|a| a.1).sum();
            if swap_bytes > 0 && pl.arena_gb > 0.0 && std::env::var_os("DSX_AUX_ADAPTIVE").is_none() {
                let total: usize = m.layers.iter().flat_map(|l| l.experts.iter()).map(|x| x.gate.bytes().len() + x.up.bytes().len() + x.down.bytes().len()).sum();
                let cap = (pl.arena_gb * 1e9) as usize;
                let extra = total.saturating_sub(cap) - total.saturating_sub(cap + swap_bytes);
                if extra > total / 20 {
                    eprintln!("aux GPUs keep fixed expert sets: their RAM copies need ~{:.0} GB more arena than --arena-gb {} (DSX_AUX_ADAPTIVE=1 swaps anyway)", extra as f64 / 1e9, pl.arena_gb);
                    for a in aux_g.iter_mut() {
                        a.2 = false;
                    }
                }
            }
        }
        gm.draft_gpu = gm.g.ordinal;
        if draft > 0 {
            let want = std::env::var("DSX_DSPARK_GPU").ok().and_then(|v| v.trim().parse::<i32>().ok());
            // on an aux GPU the stack also needs a copy of the main head, its own kernel module and scratch
            let aux_need = draft + gm.head.buf.bytes + gm.head.scale.as_ref().map_or(0, |s| s.bytes) + (512 << 20);
            let pick = match want {
                Some(o) => aux_g.iter().position(|a| a.0.ordinal == o && a.1 >= aux_need),
                None => aux_g.iter().enumerate().filter(|(_, a)| a.1 >= 4 * aux_need).max_by_key(|(_, a)| a.1).map(|(i, _)| i),
            };
            let set = match pick {
                Some(i) => {
                    aux_g[i].1 -= aux_need;
                    gm.draft_gpu = aux_g[i].0.ordinal;
                    aux_need
                }
                None => {
                    gpu0_bytes = gpu0_bytes.saturating_sub(draft);
                    draft
                }
            };
            eprintln!("DSpark draft: GPU{} ({:.2} GB set aside)", gm.draft_gpu, set as f64 / 1e9);
        }
        let mut prior: Vec<(usize, usize, u64)> = vec![];
        // automatic tiering (tier.rs): what this machine learned in earlier runs with this model (and overlay), if anything
        let model_paths: Vec<std::path::PathBuf> = match &m.src {
            crate::model::Source::Gguf(g) => g.paths.clone(),
            _ => vec![],
        };
        // DSX_TIER=0: tiering is inert. No state is looked for, read or written (no directory probed), nothing counted,
        // measured or moved, no staging buffers; --tier-reset deletes nothing; the placement below is --rank alone
        let tier_on = crate::tier::enabled();
        if !tier_on {
            eprintln!("tier: off (DSX_TIER=0): startup order from --rank alone, nothing learned, measured or moved{}",
                      if crate::tier::reset_requested() { "; --tier-reset ignored" } else { "" });
        }
        let tier_state = (tier_on && !model_paths.is_empty())
            .then(|| (crate::tier::state_path(&model_paths), crate::tier::models_id(&model_paths), crate::tier::state_name(&model_paths)));
        let candidates = if tier_on { crate::tier::state_candidates(&model_paths) } else { vec![] };
        if tier_on && crate::tier::reset_requested() {
            if let Some((_, _, name)) = &tier_state {
                let id = crate::tier::models_id(&model_paths);
                let n: usize = candidates.iter().map(|st| crate::tier::reset_files(st, &id)).sum::<usize>() + crate::tier::reset_ssd(name);
                eprintln!("tier: reset ({n} files removed): starting from the shipped ranking");
            }
        }
        let saved = crate::tier::load_for_start(tier_on, tier_state.as_ref().map(|(st, id, _)| (st.as_path(), id.as_str())), &candidates, c.n_layers, c.n_experts);
        let learned = saved.learned.clone();
        let rank: Option<Vec<(usize, usize)>> = match &pl.rank {
            None => None,
            Some(p) => {
                let v: Vec<(usize, usize, u64)> = serde_json::from_slice(&std::fs::read(p).with_context(|| format!("--rank {}", p.display()))?)
                    .with_context(|| format!("--rank {}", p.display()))?;
                prior = v.clone();
                let mut seen = std::collections::HashSet::new();
                let mut r: Vec<(usize, usize)> = v.into_iter().map(|(l, e, _)| (l, e)).filter(|x| seen.insert(*x)).collect();
                // experts the ranking does not cover go last, layer-major
                for e in 0..c.n_experts {
                    for l in 0..c.n_layers {
                        if seen.insert((l, e)) {
                            r.push((l, e));
                        }
                    }
                }
                Some(r)
            }
        };
        // learned usage reorders the startup placement (GPU stores, then arena, then file) toward what this machine uses
        let rank = if learned.tokens > 0.0 {
            eprintln!("tier: placement from {:.0} learned tokens ({:.0}% learned, {:.0}% shipped ranking)", learned.tokens, learned.alpha() * 100.0, (1.0 - learned.alpha()) * 100.0);
            Some(crate::tier::blend_rank(&prior, &learned, c.n_layers, c.n_experts))
        } else {
            rank
        };
        // static stores take the hottest experts first; the adaptive ones (the main GPU, fast-linked aux GPUs) the next
        let caps: Vec<usize> = std::iter::once(gpu0_bytes).chain(aux_g.iter().map(|a| a.1)).collect();
        let group: Vec<u8> = std::iter::once(1).chain(aux_g.iter().map(|a| a.2 as u8)).collect();
        // GPUs by UUID (stable across CUDA_VISIBLE_DEVICES orders): tiering keeps its measurements per GPU
        let uuids: Vec<String> = std::iter::once(crate::gpu::uuid(ordinal)).chain(aux_g.iter().map(|a| crate::gpu::uuid(a.0.ordinal))).collect();
        let mut tier_stores: Vec<crate::tier::StoreInfo> = vec![];
        if caps.iter().any(|&b| b > 0) {
            let sets = crate::experts::place(m, rank.as_deref(), &caps, &group);
            // staging for in-flight replacements: the largest expert's raw bytes
            let max_raw = (0..c.n_layers)
                .flat_map(|l| (0..c.n_experts).map(move |e| (l, e)))
                .map(|(l, e)| { let x = &m.layers[l].experts[e]; x.gate.bytes().len() + x.up.bytes().len() + x.down.bytes().len() })
                .max()
                .unwrap_or(0);
            if !sets[0].is_empty() {
                let mut s0 = crate::experts::GpuExperts::new(&gm.g, m, &sets[0])?;
                // DSX_ADAPT_EARLY: replacements start before a token's sync and commit after the next token's, so a stage is
                // busy for two tokens and twice the stages are needed
                s0.enable_swaps(&gm.g, if adapt_early() { 2 } else { 1 } * gm.adapt, max_raw)?;
                // tiering: a fixed set takes run-time moves, one at a time (one staging buffer)
                let tier_moves = tier_on && gm.adapt == 0 && s0.is_fast();
                if tier_moves {
                    s0.enable_swaps(&gm.g, 1, max_raw)?;
                }
                tier_stores.push(crate::tier::StoreInfo {
                    uuid: uuids[0].clone(),
                    name: gm.g.name.clone(),
                    link_gbs: probe.iter().find(|p| p.ordinal == ordinal).map_or(0.0, |p| p.h2d_gbs),
                    tier_swaps: tier_moves,
                    swaps: s0.swap_room() > 0,
                });
                gm.exp0 = Some(s0);
            } else {
                // store 0 is always the main GPU's (tier.rs locations count stores from it)
                tier_stores.push(crate::tier::StoreInfo { uuid: uuids[0].clone(), name: gm.g.name.clone(), link_gbs: 0.0, tier_swaps: false, swaps: false });
            }
            let mut msg = format!("experts resident: GPU{ordinal} {} ({:.1} GB{})", sets[0].len(), gm.exp0.as_ref().map_or(0, |x| x.bytes) as f64 / 1e9,
                                  if tier_stores[0].tier_swaps { ", tier moves" } else { "" });
            for ((ga, _, adaptive, stream, bw), set) in aux_g.into_iter().zip(sets.iter().skip(1)) {
                if set.is_empty() {
                    continue;
                }
                let mut exp = crate::experts::GpuExperts::new(&ga, m, set)?;
                let adaptive = adaptive && exp.is_fast();
                if adaptive {
                    // DSX_ADAPT_AUX: in-flight replacements on aux GPUs (default DSX_ADAPT)
                    let n = std::env::var("DSX_ADAPT_AUX").ok().and_then(|v| v.parse().ok()).unwrap_or(gm.adapt);
                    exp.enable_swaps(&ga, if adapt_early() { 2 } else { 1 } * n, max_raw)?;
                }
                let tier_moves = tier_on && !adaptive && exp.is_fast();
                if tier_moves {
                    exp.enable_swaps(&ga, 1, max_raw)?;
                }
                tier_stores.push(crate::tier::StoreInfo { uuid: crate::gpu::uuid(ga.ordinal), name: ga.name.clone(), link_gbs: bw, tier_swaps: tier_moves, swaps: exp.swap_room() > 0 });
                let pre = if pl.prefill_chunk > 0 { Some(prefill::AuxPrefill::new(&ga, m, pl.prefill_chunk, stream, bw)?) } else { None };
                msg += &format!(", GPU{} {} ({:.1} GB, {}{}, {bw:.1} GB/s link)", ga.ordinal, set.len(), exp.bytes as f64 / 1e9,
                                if adaptive { "adaptive" } else if tier_moves { "static, tier moves" } else { "static" }, if stream { ", streams prefill experts" } else { "" });
                gm.aux.push(Aux { g: ga, exp, pre, xdev: 0, adaptive, ev: vec![], tev: None });
            }
            gm.g.bind();
            eprintln!("{msg}");
        }
        if let Some(x) = std::env::var("DSX_ROUTE_BIAS").ok().and_then(|v| v.parse::<f32>().ok()) {
            let mut b = vec![0f32; c.n_layers * c.n_experts];
            for l in 0..c.n_layers {
                for e in 0..c.n_experts {
                    if gm.resident(l, e) {
                        b[l * c.n_experts + e] = x;
                    }
                }
            }
            gm.bonus = Some(gm.g.upload(&b)?);
            eprintln!("route bias {x} toward GPU-resident experts (changes the model's routing)");
        }
        if gm.cpu_moe.is_some() && std::env::var_os("DSX_SYNC_MOE").is_none() {
            // the CPU worker owns the pool from here on
            gm.cpu_moe = None;
            let xch: &'static crate::handoff::Xch = Box::leak(Box::new(crate::handoff::Xch::new(c.dim)?));
            let on_cpu: Vec<Vec<bool>> = (0..c.n_layers)
                .map(|l| {
                    (0..c.n_experts)
                        .map(|e| !gm.resident(l, e))
                        .collect()
                })
                .collect();
            let ms: &'static Model = unsafe { std::mem::transmute::<&Model, &'static Model>(m) };
            let arena: Option<&'static crate::experts::Arena> = if pl.arena_gb > 0.0 {
                let order: Vec<(usize, usize)> = rank.clone().unwrap_or_else(|| (0..c.n_experts).flat_map(|e| (0..c.n_layers).map(move |l| (l, e))).collect());
                // the CPU's experts, and those an adaptive store may evict back to it
                let adaptive0 = gm.adapt > 0 && gm.exp0.as_ref().is_some_and(|s| s.is_fast());
                let cpu: Vec<(usize, usize)> = order
                    .into_iter()
                    .filter(|&(l, e)| {
                        on_cpu[l][e] || (adaptive0 && gm.exp0.as_ref().unwrap().has(l, e)) || gm.aux.iter().any(|a| a.adaptive && a.exp.has(l, e))
                    })
                    .collect();
                m.drop_page_cache();
                let t = std::time::Instant::now();
                let (a, rest) = crate::experts::Arena::new(m, &cpu, (pl.arena_gb * 1e9) as usize)?;
                eprintln!("arena: {} experts, {:.1} GB in {:.0} s; {} left in the file", a.len(), a.bytes as f64 / 1e9, t.elapsed().as_secs_f64(), rest.len());
                // If O_DIRECT was unavailable the arena filled through the mmap: evict those pages again now that the
                // arena owns the bytes, before the server starts serving at near-full RAM.
                m.drop_page_cache();
                Some(Box::leak(Box::new(a)))
            } else {
                None
            };
            gm.arena = arena;
            // before the CPU worker starts: it counts picks into the process-wide tier state when there is one
            let tier = tier_on.then(|| crate::tier::Tier::init(c.n_layers, c.n_experts));
            gm.worker = Some(crate::handoff::CpuWorker::spawn(ms, xch, on_cpu, c.top_k, arena, visits.iter().map(|v| v.0).collect()));
            // tiering state is per process: only the first model's shape gets it (a second model, e.g. in a bench, runs without)
            let tier_ok = tier.is_some_and(|t| t.claim(c.n_layers, c.n_experts));
            if let (true, Some(tier), Some(path), Some((state, id, name))) = (tier_ok, tier, model_paths.first().cloned(), tier_state.clone()) {
                gm.tier = Some(tier);
                let ne = c.n_experts;
                // where every expert is computed from now: a GPU store, the arena, else the file side
                for l in 0..c.n_layers {
                    for e in 0..ne {
                        let loc = if gm.exp0.as_ref().is_some_and(|s| s.has(l, e)) {
                            crate::tier::LOC_GPU
                        } else if let Some(i) = gm.aux.iter().position(|a| a.exp.has(l, e)) {
                            crate::tier::LOC_GPU + 1 + i as u8
                        } else if arena.is_some_and(|a| a.get(l, e).is_some()) {
                            crate::tier::LOC_ARENA
                        } else {
                            crate::tier::LOC_FILE
                        };
                        tier.set_loc(l, e, loc);
                        tier.set_in_arena(l, e, arena.is_some_and(|a| a.get(l, e).is_some()));
                    }
                }
                // experts swap only within the same quant types
                let mut kinds: HashMap<(crate::gguf::GType, crate::gguf::GType), u32> = HashMap::new();
                let keys: Vec<u32> = (0..c.n_layers * ne)
                    .map(|i| {
                        let x = &m.layers[i / ne].experts[i % ne];
                        let n = kinds.len() as u32;
                        *kinds.entry((x.gate.ty, x.down.ty)).or_insert(n)
                    })
                    .collect();
                tier.set_keys(keys);
                let lens: Vec<[u32; 3]> = (0..c.n_layers)
                    .flat_map(|l| (0..ne).map(move |e| (l, e)))
                    .map(|(l, e)| {
                        let x = &m.layers[l].experts[e];
                        [x.gate.bytes().len() as u32, x.up.bytes().len() as u32, x.down.bytes().len() as u32]
                    })
                    .collect();
                // moves from the CPU need a fixed-set store, exchanges two stores that can swap, arena moves an arena
                if tier_stores.iter().any(|s| s.tier_swaps) || tier_stores.iter().filter(|s| s.swaps).count() >= 2 || arena.is_some() {
                    // pinned slots for the experts on their way to a GPU (the background thread fills them); an exchange
                    // carries two experts
                    let max_raw = lens.iter().map(|l| l.iter().map(|&n| n as usize).sum::<usize>()).max().unwrap_or(0);
                    match crate::gpu::HostBuf::new(crate::tier::PREFETCH_SLOTS * 2 * max_raw) {
                        Ok(b) => {
                            let b: &'static crate::gpu::HostBuf = Box::leak(Box::new(b));
                            tier.set_prefetch(crate::tier::Prefetch::new(b.host_ptr(), 2 * max_raw, crate::tier::PREFETCH_SLOTS));
                            gm.tier_swap = true;
                        }
                        Err(e) => eprintln!("tier: no prefetch buffer ({e}): GPU sets stay as placed"),
                    }
                    gm.g.bind();
                }
                tier.set_stores(tier_stores.clone());
                if gm.exp0.is_some() {
                    gm.tev0 = Some([gm.g.timed_event()?, gm.g.timed_event()?]);
                }
                // before the CPU wait, after it, after each aux GPU's wait
                gm.twait = Some((0..2 + gm.aux.len()).map(|_| gm.g.timed_event()).collect::<Result<Vec<_>>>()?);
                for a in gm.aux.iter_mut() {
                    a.tev = Some([a.g.timed_event()?, a.g.timed_event()?]);
                }
                gm.g.bind();
                let file_side: Vec<(usize, usize)> = (0..c.n_layers * ne).filter(|&i| tier.loc(i) == crate::tier::LOC_FILE).map(|i| (i / ne, i % ne)).collect();
                let fs_bytes: u64 = file_side.iter().map(|&(l, e)| lens[l * ne + e].iter().map(|&n| n as u64).sum::<u64>()).sum();
                // the model's medium, measured: a slow one (HDD, network, SATA) gets an SSD buffer for the file side
                let read = crate::tier::measure_read_mb_s(&path);
                let slow = crate::tier::rotational(&path) == Some(true) || read.is_some_and(|v| v < crate::tier::SLOW_READ_MB_S);
                // copies to another disk only when asked for (DSX_TIER_SSD=1); a slow medium is announced either way
                if slow && fs_bytes > 0 {
                    if crate::tier::opt_in("DSX_TIER_SSD") {
                        crate::tier::attach_ssd(tier, &path, &id, &name, lens, fs_bytes);
                    } else {
                        eprintln!("tier: model on a slow medium; DSX_TIER_SSD=1 would copy up to {:.0} GB of its file side into an SSD buffer on another device",
                                  (fs_bytes.min(crate::tier::SSD_MAX_BYTES)) as f64 / 1e9);
                    }
                }
                let warm = crate::tier::opt_in("DSX_TIER_WARM");
                if warm {
                    eprintln!("tier: page-cache warming on (DSX_TIER_WARM=1): pauses read up to {:.0} GB of the hottest file-side experts",
                              crate::tier::WARM_MAX_BYTES as f64 / 1e9);
                }
                eprintln!("tier: {} experts on the file side ({:.1} GB), model medium {}{}; state {}", file_side.len(), fs_bytes as f64 / 1e9,
                          read.map_or("unmeasured".to_string(), |v| format!("{v:.0} MB/s")), if slow { " (slow)" } else { "" }, state.display());
                let files: Vec<String> = model_paths.iter().map(|p| p.display().to_string()).collect();
                let bg = crate::tier::Background {
                    tier, state, id, files, top_k: c.top_k, saved,
                    model_disk: crate::tier::disk_key(&path), model_read_mb_s: read, slow_media: slow, warm,
                };
                crate::tier::remove_stale_temps(&bg.state);
                let mb: &'static ModelExperts = Box::leak(Box::new(ModelExperts(ms, arena)));
                gm.tier_thread = crate::tier::Tier::spawn(bg, mb);
            }
            // adaptive residency starts from the calibration prior: each expert's expected decayed score (its share of
            // the calibration tokens per layer x 1 / (1 - decay)), so placed experts keep their slots until the live
            // routing disagrees, instead of every slot looking idle at the first token
            if let Some(w) = gm.worker.as_ref() {
                let per_layer: u64 = prior.iter().filter(|x| x.0 == 0).map(|x| x.2).sum::<u64>().max(1) / c.top_k as u64;
                for &(l, e, n) in &prior {
                    let v = n as f32 / per_layer as f32 / (1.0 - crate::handoff::decay());
                    w.score[l * c.n_experts + e].store(v.to_bits(), std::sync::atomic::Ordering::Relaxed);
                }
            }
            gm.xch_dev = xch.buf.dev_ptr(&gm.g)?;
            for a in gm.aux.iter_mut() {
                a.xdev = xch.buf.dev_ptr(&a.g)?;
            }
            gm.g.bind();
            gm.xch = Some(xch);
        }
        if std::env::var_os("DSX_EVPROF").is_some() {
            for _ in 0..c.n_layers * EV_N {
                gm.ev0.push(gm.g.timed_event()?);
            }
            for a in gm.aux.iter_mut() {
                for _ in 0..c.n_layers * 4 {
                    a.ev.push(a.g.timed_event()?);
                }
            }
            gm.g.bind();
            gm.evprof = Some(Default::default());
        }
        // the loop's extra visits go through the CPU worker's handoff (DSX_SYNC_MOE and HF checkpoints have none)
        anyhow::ensure!(gm.lp.is_none() || gm.worker.is_some(), "--loop needs the CPU expert worker (a GGUF export, DSX_SYNC_MOE unset)");
        Ok(gm)
    }

    /// true when a GPU store (main or aux) holds expert e of layer l
    fn resident(&self, l: usize, e: usize) -> bool {
        self.exp0.as_ref().is_some_and(|s| s.has(l, e)) || self.aux.iter().any(|a| a.exp.has(l, e))
    }

    /// The aux GPUs' part of one pass over all layers (T tokens): per layer each waits for the main GPU's picks, runs
    /// its resident ones and hands its sum back in its own slot.
    fn enqueue_aux(&self, t: usize) -> Result<()> {
        let Some(xch) = self.xch else { return Ok(()) };
        let c = &self.m.cfg;
        for (i, a) in self.aux.iter().enumerate() {
            let (g1, s1) = (&a.g, &a.exp);
            for vi in 0..self.n_visits() {
                let (li, pass) = self.visit(vi);
                let seq = self.seq_base + vi as u32 + 1;
                g1.wait_value(a.xdev + crate::handoff::ROUTE as u64, seq)?;
                let ev = |k: usize| if a.ev.is_empty() || pass > 0 { Ok(()) } else { g1.record(a.ev[li * 4 + k], false) };
                ev(0)?;
                g1.htod(s1.sel.ptr, xch.sel(t * c.top_k))?;
                g1.htod(s1.wts.ptr, xch.wts(t * c.top_k))?;
                g1.htod(s1.x.ptr, xch.x(t))?;
                ev(1)?;
                let timed = if t == 1 && pass == 0 && self.tier_sample == Some(li) { a.tev } else { None };
                if let Some([e0, _]) = timed {
                    g1.record(e0, false)?;
                }
                if t == 1 {
                    s1.run_device(g1, li, s1.sel.ptr, s1.wts.ptr, c.top_k, s1.x.ptr, s1.out.ptr)?;
                } else {
                    s1.run_device_fast(g1, li, s1.sel.ptr, s1.wts.ptr, c.top_k, t, s1.x.ptr, s1.out.ptr)?;
                }
                if let Some([_, e1]) = timed {
                    g1.record(e1, false)?;
                }
                ev(2)?;
                g1.dtoh(xch.y_aux(i, t), s1.out.ptr)?;
                ev(3)?;
                g1.write_value(a.xdev + crate::handoff::aux_flag(i) as u64, seq)?;
            }
        }
        Ok(())
    }

    /// Router, shared expert and the main GPU's resident experts here; CPU and aux GPUs through the exchange; no host
    /// sync.
    /// `x` [t][dim] in, `a` [t][dim] out (t <= 8).
    fn moe_fast_t(&mut self, li: usize, x: u64, a: u64, t: usize) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let d = c.dim;
        // the handoff counts visits (with the loop adapter the core layers come once per pass)
        let vi = self.cur_visit;
        let seq = self.seq_base + vi as u32 + 1;
        let lora = self.cur_lora;
        let sampled = self.cur_pass == 0 && self.tier_sample == Some(li);
        let l = &self.layers[li];
        self.ev(li, 1)?;
        self.gemv_t(&l.gate_w, x, self.tmp.ptr, t)?;
        let idx_buf = self.tmp2.ptr; // [t][k] i32 then [t][k] f32 at +256
        // one token: top-k and publish in one launch (router_publish, below)
        let fused = t == 1 && !self.skip_experts && self.pregate.is_none();
        if !fused {
            self.g.launch(self.k["router_topk"], (t as u32, 1, 1), 32, 0, &[Arg::P(self.tmp.ptr), Arg::P(l.gate_bias.ptr), Arg::P(idx_buf), Arg::P(idx_buf + 256), Arg::I(c.n_experts as i32), Arg::I(c.top_k as i32), Arg::F(c.route_scale), Arg::P(self.bonus_ptr(li))])?;
        }
        if let (Some(pg), 1) = (self.pregate.as_ref(), t) {
            // actual picks of this layer next to the prediction made one layer earlier
            self.g.dtod(pg.ptr + (li * 64 + 32) as u64, idx_buf, c.top_k * 4)?;
            if li + 1 < c.n_layers && std::env::var("DSX_PREGATE").is_ok_and(|v| v == "1") {
                let ln = &self.layers[li + 1];
                let scratch = pg.ptr + (c.n_layers * 64) as u64; // [8] i32 then [8] f32 weights
                self.gemv_t(&ln.gate_w, x, self.tmp.ptr, 1)?;
                self.g.launch(self.k["router_topk"], (1, 1, 1), 32, 0, &[Arg::P(self.tmp.ptr), Arg::P(ln.gate_bias.ptr), Arg::P(pg.ptr + ((li + 1) * 64) as u64), Arg::P(scratch + 32), Arg::I(c.n_experts as i32), Arg::I(8), Arg::F(c.route_scale), Arg::P(0)])?;
            }
        }
        self.ev(li, 2)?;
        let d0 = self.xch_dev;
        if self.skip_experts {
            // profiling only (DSX_SKIP_EXPERTS=1): the dense half without routed experts (wrong output)
            let l = &self.layers[li];
            let inter = c.inter;
            let (g_ptr, u_ptr, hm) = (self.tmp.ptr, self.tmp.ptr + (t * inter * 4) as u64, self.tmp.ptr + (2 * t * inter * 4) as u64);
            self.gemv_t(&l.sh_gate, x, g_ptr, t)?;
            self.gemv_t(&l.sh_up, x, u_ptr, t)?;
            self.g.launch(self.k["swiglu"], ((inter as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(g_ptr), Arg::P(u_ptr), Arg::I(inter as i32), Arg::P(0), Arg::P(hm), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
            return self.gemv_t(&l.sh_down, hm, a, t);
        }
        // DSX_DEFER (decode): the CPU may still be reading the previous layer's picks and input; publishing overwrites them
        let deferred = crate::handoff::defer().is_some() && t == 1;
        if deferred && vi > 0 {
            self.flag_wait(d0 + crate::handoff::XACK as u64, seq - 1)?;
        }
        if fused {
            self.g.launch(self.k["router_publish"], (1, 1, 1), 1024, 0, &[Arg::P(self.tmp.ptr), Arg::P(self.layers[li].gate_bias.ptr), Arg::P(idx_buf), Arg::P(idx_buf + 256), Arg::I(c.n_experts as i32), Arg::I(c.top_k as i32), Arg::F(c.route_scale), Arg::P(self.bonus_ptr(li)), Arg::P(x), Arg::I(d as i32), Arg::P(d0), Arg::I(seq as i32)])?;
        } else {
            self.g.launch(self.k["publish_route"], (1, 1, 1), 1024, 0, &[Arg::P(idx_buf), Arg::P(idx_buf + 256), Arg::I(c.top_k as i32), Arg::P(x), Arg::I(d as i32), Arg::P(d0), Arg::I(seq as i32), Arg::I(t as i32)])?;
        }
        let timed = if t == 1 && sampled { self.tev0 } else { None };
        if let Some([a, _]) = timed {
            self.g.record(a, false)?;
        }
        match self.exp0.as_ref() {
            Some(s0) if t == 1 => s0.run_device(&self.g, li, idx_buf, idx_buf + 256, c.top_k, x, self.out0.ptr)?,
            Some(s0) => s0.run_device_fast(&self.g, li, idx_buf, idx_buf + 256, c.top_k, t, x, self.out0.ptr)?,
            None => self.g.memset(self.out0.ptr, t * d * 4)?,
        }
        if let Some([_, b]) = timed {
            self.g.record(b, false)?;
        }
        self.ev(li, 3)?;
        let inter = c.inter;
        let (g_ptr, u_ptr, hm) = (self.tmp.ptr, self.tmp.ptr + (t * inter * 4) as u64, self.tmp.ptr + (2 * t * inter * 4) as u64);
        let l = &self.layers[li];
        // one token, Q8_0 gate and up on the one-row-per-warp path: both dots and swiglu in one launch (gemv_q8r_gu)
        let gu = |w: &DMat| w.ty == GType::Q8_0 && w.q8r && !w.act_fp8 && w.rows >= 2048;
        if t == 1 && self.fuse2 && self.q8r1 && gu(&l.sh_gate) && gu(&l.sh_up) && lora.is_none() {
            let ((gw, gs, _), (uw, us, _)) = (l.sh_gate.ptrs(0), l.sh_up.ptrs(0));
            self.g.launch(self.k["gemv_q8r_gu"], ((inter as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(gw), Arg::P(gs), Arg::P(uw), Arg::P(us), Arg::P(x), Arg::P(hm), Arg::I(inter as i32), Arg::I(l.sh_gate.cols as i32), Arg::F(c.swiglu_limit)])?;
        } else {
            self.gemv_t(&l.sh_gate, x, g_ptr, t)?;
            self.gemv_t(&l.sh_up, x, u_ptr, t)?;
            if let Some(lo) = &lora {
                self.lora_add(&lo.w1, x, d, false, g_ptr, inter, t, looped::Z_W1, lo.scale)?;
                self.lora_add(&lo.w3, x, d, false, u_ptr, inter, t, looped::Z_W3, lo.scale)?;
            }
            self.g.launch(self.k["swiglu"], ((inter as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(g_ptr), Arg::P(u_ptr), Arg::I(inter as i32), Arg::P(0), Arg::P(hm), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
        }
        self.gemv_t(&self.layers[li].sh_down, hm, a, t)?;
        if let Some(lo) = &lora {
            self.lora_add(&lo.w2, hm, inter, false, a, d, t, looped::Z_W2, lo.scale)?;
        }
        self.ev(li, 4)?;
        // tiering: in the sampled layer, time the main GPU's waits for the CPU's experts and then the aux GPUs'
        let waits = if t == 1 && sampled { self.twait.clone() } else { None };
        if let Some(w) = &waits {
            self.g.record(w[0], false)?;
        }
        // the CPU's experts: this visit's (or, deferred, the previous visit's; the last visit, and with the loop adapter
        // the anchor and the end of each pass, wait for their own too: the residual there must be complete)
        let nv = self.n_visits();
        let flush = |v: usize| v + 1 == nv || self.lp.as_ref().is_some_and(|g| g.flush(v));
        let last = flush(vi);
        let carried = vi > 0 && !flush(vi - 1);
        self.flag_wait(d0 + crate::handoff::CPU as u64, seq)?;
        let mut cpu_mask = 1;
        // one token, deferred: the injection and the 16-byte post-weights copy go into the combine launch (combine_post)
        let fuse = deferred && self.combine_fused;
        let mut inj_off = -1i32;
        if deferred {
            // deferred slots: even visits bit 1, odd visits bit 2
            let slot = |v: usize| if v % 2 == 0 { 2 } else { 4 };
            // deferred experts enter the residual with their own layer's output weights (adding them to the next layer's
            // expert output instead mixes them with the wrong weights: KL 0.395 vs 0.383 at DSX_DEFER=3)
            let inject = true;
            if inject {
                // this layer's output weights (mix_f, from the par stream), for its own deferred experts next layer
                self.hc_join_main()?;
                if !fuse {
                    self.g.dtod(self.dpost.ptr + ((vi % 2) * 16) as u64, self.mix_f.ptr + 16, 16)?;
                }
            }
            if carried {
                self.flag_wait(d0 + crate::handoff::CPUD as u64, seq - 1)?;
                if inject {
                    let off = if (vi - 1) % 2 == 0 { crate::handoff::y_cpu2(d) } else { crate::handoff::y_cpu3(d) };
                    if fuse {
                        inj_off = off as i32;
                    } else {
                        self.hc_join_main()?;
                        self.g.launch(self.k["hc_add_post"], ((d as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(self.h.ptr), Arg::P(d0 + off as u64), Arg::P(self.dpost.ptr + (((vi - 1) % 2) * 16) as u64), Arg::I(d as i32)])?;
                    }
                } else {
                    cpu_mask |= slot(vi - 1);
                }
            }
            if last {
                self.flag_wait(d0 + crate::handoff::CPUD as u64, seq)?;
                cpu_mask |= slot(vi);
            }
        }
        self.ev(li, 5)?;
        if let Some(w) = &waits {
            self.g.record(w[1], false)?;
        }
        for i in 0..self.aux.len() {
            self.flag_wait(d0 + crate::handoff::aux_flag(i) as u64, seq)?;
            if let Some(w) = &waits {
                self.g.record(w[2 + i], false)?;
            }
        }
        self.ev(li, 6)?;
        if fuse {
            let prev = self.dpost.ptr + (((vi + 1) % 2) * 16) as u64; // (vi - 1) % 2, used only when carried
            self.g.launch(
                self.k["combine_post"],
                ((d as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[Arg::P(a), Arg::P(self.out0.ptr), Arg::P(d0), Arg::I(d as i32), Arg::I(cpu_mask), Arg::I(self.aux.len() as i32), Arg::I(crate::handoff::y_cpu2(d) as i32), Arg::I(crate::handoff::y_cpu3(d) as i32), Arg::P(self.h.ptr), Arg::I(inj_off), Arg::P(prev), Arg::P(self.dpost.ptr + ((vi % 2) * 16) as u64), Arg::P(self.mix_f.ptr), Arg::I(self.fuse4 as i32)],
            )?;
            // the layer's closing hc_post ran inside combine_post
            self.post_ffn_done = self.fuse4;
        } else {
            self.g.launch(self.k["combine_experts"], (((t * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(a), Arg::P(self.out0.ptr), Arg::P(d0), Arg::I(d as i32), Arg::I(cpu_mask), Arg::I(self.aux.len() as i32), Arg::I(t as i32), Arg::I(crate::handoff::y_cpu2(d) as i32), Arg::I(crate::handoff::y_cpu3(d) as i32)])?;
        }
        self.ev(li, 7)
    }

    /// attention for t <= 8 queries (sparse_attn's contract): split-K partials, then the merge with the sink.
    /// DSX_OLD_ATTN=1 runs the serial single-kernel version.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sparse_attn_small(&self, t: usize, q: u64, win: u64, win_idx: u64, w: usize, comp: u64, comp_idx: u64, k: usize, sinks: u64, o: u64) -> Result<()> {
        let c = &self.m.cfg;
        let (nh, hd) = (c.n_heads, c.head_dim);
        let scale = 1.0 / (hd as f32).sqrt();
        if std::env::var_os("DSX_OLD_ATTN").is_some() {
            return self.g.launch(self.k["sparse_attn"], (t as u32, (nh / 8) as u32, 1), 256, 0, &[Arg::P(q), Arg::P(win), Arg::P(win_idx), Arg::I(w as i32), Arg::P(comp), Arg::P(comp_idx), Arg::I(k as i32), Arg::P(sinks), Arg::P(o), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(scale)]);
        }
        let s = (w + k).div_ceil(32);
        anyhow::ensure!(s <= ATTN_SPLITS, "attention over {} rows: more than {ATTN_SPLITS} tiles", w + k);
        self.g.launch(self.k["sparse_attn_tile"], (t as u32, (nh / 16) as u32, s as u32), 256, 0, &[Arg::P(q), Arg::P(win), Arg::P(win_idx), Arg::I(w as i32), Arg::P(comp), Arg::P(comp_idx), Arg::I(k as i32), Arg::P(self.attn_part.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(scale)])?;
        self.g.launch(self.k["sparse_attn_merge"], (t as u32, nh as u32, 1), 256, 0, &[Arg::P(self.attn_part.ptr), Arg::I(s as i32), Arg::P(sinks), Arg::P(o), Arg::I(nh as i32), Arg::I(hd as i32)])
    }

    /// Between tokens, on every adaptive store (the main GPU's, fast-linked aux GPUs'): make finished replacements
    /// resident, then start up to `adapt` more per store: non-resident experts with the highest decayed usage take the
    /// slot of the coldest same-typed resident across the stores with room.
    /// The GPUs and the CPU worker are idle here (step downloaded the logits). An expert is computed by exactly one
    /// side in every token: the CPU stops at commit, starts again at eviction.
    /// Runs after the token's last launch and before its sync, while GPU0 still computes the last layer and the head:
    /// picks replacements and starts them (their copies wait for the token on the side stream); the victims' on_cpu flags
    /// go to `adapt_flags` for after the sync. Finished replacements are committed after the sync (`adapt_commit`).
    fn adapt_step(&mut self) -> Result<()> {
        let ne = self.m.cfg.n_experts;
        let (Some(w), Some(arena)) = (self.worker.as_ref(), self.arena) else { return Ok(()) };
        // replacements in flight on any store, tiering's included
        let pending: std::collections::HashSet<(usize, usize)> =
            self.exp0.iter().flat_map(|s| s.pending()).chain(self.aux.iter().flat_map(|a| a.exp.pending())).collect();
        let tier = self.tier;
        let flags = &mut self.adapt_flags;
        let mut stores: Vec<(&Gpu, &mut crate::experts::GpuExperts)> =
            self.exp0.as_mut().map(|s| (&self.g, s)).into_iter().chain(self.aux.iter_mut().filter(|a| a.adaptive).map(|a| (&a.g, &mut a.exp))).collect();
        // at most `adapt` new replacements per token (the stages hold two tokens' worth)
        let room: usize = stores.iter().map(|(_, s)| s.swap_room()).sum::<usize>().min(self.adapt);
        if room == 0 {
            return Ok(());
        }
        let sc = |l: usize, e: usize| f32::from_bits(w.score[l * ne + e].load(std::sync::atomic::Ordering::Relaxed));
        let mut cand: Vec<(f32, usize, usize)> = (0..w.score.len())
            .filter_map(|i| {
                let (l, e) = (i / ne, i % ne);
                let v = sc(l, e);
                (v >= 1.0 && w.on_cpu[i].load(std::sync::atomic::Ordering::Relaxed) && !pending.contains(&(l, e)) && arena.get(l, e).is_some()).then_some((v, l, e))
            })
            .collect();
        cand.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        cand.truncate(room * 4);
        // per store: residents by quant types, coldest last (popped first)
        type Victims = std::collections::HashMap<(crate::gguf::GType, crate::gguf::GType), Vec<(f32, usize, usize)>>;
        let mut victims: Vec<Victims> = stores
            .iter()
            .map(|(_, s)| {
                let mut v: Victims = Default::default();
                for (vl, ve) in s.residents() {
                    // an expert tiering exchanged in to take work off a late GPU stays while it rests
                    if tier.is_some_and(|t| t.rests(vl, ve)) {
                        continue;
                    }
                    v.entry(s.types(vl, ve).unwrap()).or_default().push((sc(vl, ve), vl, ve));
                }
                for x in v.values_mut() {
                    x.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                }
                v
            })
            .collect();
        let mut started = 0;
        for &(v, l, e) in cand.iter() {
            if started == room {
                break;
            }
            let x = &self.m.layers[l].experts[e];
            let key = (x.gate.ty, x.down.ty);
            let best = (0..stores.len())
                .filter(|&i| stores[i].1.swap_room() > 0)
                .filter_map(|i| victims[i].get(&key).and_then(|list| list.last()).map(|&(vs, _, _)| (vs, i)))
                .min_by(|a, b| a.0.total_cmp(&b.0));
            let Some((vs, i)) = best else { continue };
            if vs >= v * 0.5 {
                continue; // hysteresis: replace only clearly colder residents
            }
            let (_, vl, ve) = victims[i].get_mut(&key).unwrap().pop().unwrap();
            let raw = arena.get(l, e).unwrap();
            let (g, s) = &mut stores[i];
            if !s.begin_swap(g, (vl, ve), (l, e), raw)? {
                break;
            }
            flags.push((vl * ne + ve, true));
            if let Some(t) = tier {
                t.set_loc(vl, ve, if arena.get(vl, ve).is_some() { crate::tier::LOC_ARENA } else { crate::tier::LOC_FILE });
            }
            started += 1;
            self.adapt_swaps += 1;
            if let Some(t) = tier {
                t.note_adaptive_swap();
            }
        }
        Ok(())
    }

    /// After a token's sync: make finished replacements resident (table writes precede the next token's kernels)
    fn adapt_commit(&mut self) -> Result<()> {
        self.commit_swaps(false)
    }

    /// Before a multi-token pass (prefill, verify, eval): finish and commit every in-flight replacement.
    pub(crate) fn adapt_flush(&mut self) -> Result<()> {
        self.commit_swaps(true)
    }

    /// Commit finished replacements on every store that swaps (adaptive ones, and fixed sets taking tiering's moves):
    /// the CPU stops computing the new experts, tiering learns their store and frees their prefetch slots.
    fn commit_swaps(&mut self, all: bool) -> Result<()> {
        let ne = self.m.cfg.n_experts;
        let Some(w) = self.worker.as_ref() else { return Ok(()) };
        let tier = self.tier;
        let mut done: Vec<(usize, usize, usize)> = vec![];
        if let Some(s) = self.exp0.as_mut() {
            for (l, e) in s.commit_ready(&self.g, all)? {
                done.push((0, l, e));
            }
        }
        for (i, a) in self.aux.iter_mut().enumerate() {
            for (l, e) in a.exp.commit_ready(&a.g, all)? {
                done.push((i + 1, l, e));
            }
        }
        for (st, l, e) in done {
            w.on_cpu[l * ne + e].store(false, std::sync::atomic::Ordering::Relaxed);
            if let Some(t) = tier {
                t.set_loc(l, e, crate::tier::LOC_GPU + st as u8);
                if let Some(k) = self.tier_moves.iter().position(|m| m.0 == (l, e)) {
                    let (_, slot) = self.tier_moves.swap_remove(k);
                    // an exchange has two copies in flight: the slot is free once both landed
                    if !self.tier_moves.iter().any(|m| m.1 == slot) {
                        if let Some(pf) = t.prefetch() {
                            pf.release(slot);
                        }
                    }
                }
            }
        }
        self.g.bind();
        Ok(())
    }

    /// Between tokens (and, with `idle`, in a pause): start at most one of tiering's planned moves, checked against the
    /// current state (a stale plan is dropped). GPU moves use the protocol of adapt_step: a victim leaves its store's
    /// table now and the CPU computes it from the next token on; the new expert enters a table only at commit, after its
    /// copy completed.
    /// * A move from the CPU: the new expert (on no GPU) replaces a colder resident of a fixed-set store.
    /// * An exchange: the new expert leaves a late GPU for an early one, whose colder victim takes its slot there. Both
    ///   leave their tables before either copy starts, so no expert is ever resident on two GPUs; until their copies
    ///   land, the CPU computes both.
    /// * A move into the arena (pauses only): a hot expert of the file side takes a cold one's place in the arena.
    fn tier_step(&mut self, idle: bool) -> Result<bool> {
        let (Some(t), Some(w)) = (self.tier, self.worker.as_ref()) else { return Ok(false) };
        if self.tier_off {
            return Ok(false);
        }
        let Some(pf) = t.prefetch() else { return Ok(false) };
        let Some((slot, mv)) = pf.take(idle) else { return Ok(false) };
        let m = self.m;
        let ne = m.cfg.n_experts;
        let ((l, e), (vl, ve)) = (mv.new, mv.victim);
        let (x, v) = (&m.layers[l].experts[e], &m.layers[vl].experts[ve]);
        let types = (x.gate.ty, x.down.ty);
        let fits = |raw: [&[u8]; 3], x: &crate::model::Expert| raw[0].len() == x.gate.bytes().len() && raw[1].len() == x.up.bytes().len() && raw[2].len() == x.down.bytes().len();
        let busy = self.exp0.iter().flat_map(|s| s.pending()).chain(self.aux.iter().flat_map(|a| a.exp.pending())).any(|p| p == (l, e) || p == (vl, ve));
        let on_cpu = |l: usize, e: usize| w.on_cpu[l * ne + e].load(std::sync::atomic::Ordering::Relaxed);
        let side = |(l, e): (usize, usize)| if self.arena.is_some_and(|a| a.get(l, e).is_some()) { crate::tier::LOC_ARENA } else { crate::tier::LOC_FILE };
        let (loc_new, loc_victim) = (side((l, e)), side((vl, ve)));
        if mv.store == crate::tier::TO_ARENA {
            // the new expert has no arena copy and is the CPU's or a GPU resident; the victim's copy is either read by the CPU (it computes the
            // victim) or by nobody (the victim is resident on a fixed-set store; an adaptive store's residents keep theirs).
            // Nothing is in a copy, and once the streams are done nothing reads the arena in a pause.
            let victim_ok = (on_cpu(vl, ve) && !self.resident(vl, ve))
                || (self.exp0.as_ref().is_some_and(|s| s.has(vl, ve)) && self.adapt == 0)
                || self.aux.iter().any(|a| !a.adaptive && a.exp.has(vl, ve));
            // (a GPU resident gets a copy before an exchange takes it into an adaptive store)
            let ok = idle && !busy && (on_cpu(l, e) || self.resident(l, e)) && loc_new == crate::tier::LOC_FILE && victim_ok
                && self.arena.is_some_and(|a| a.get(vl, ve).is_some());
            let mut done = false;
            if let (true, Some(arena), Some(raw)) = (ok, self.arena, pf.parts(slot)) {
                if fits(raw, x) {
                    self.g.sync()?;
                    self.g.side_sync()?;
                    for a in &self.aux {
                        a.g.sync()?;
                        a.g.side_sync()?;
                    }
                    done = arena.replace((vl, ve), (l, e), raw);
                }
            }
            if done {
                if t.loc(l * ne + e) == crate::tier::LOC_FILE {
                    t.set_loc(l, e, crate::tier::LOC_ARENA);
                }
                t.set_in_arena(l, e, true);
                t.set_in_arena(vl, ve, false);
                if t.loc(vl * ne + ve) == crate::tier::LOC_ARENA {
                    t.set_loc(vl, ve, crate::tier::LOC_FILE);
                }
                t.note_done(&mv);
                self.tier_swaps += 1;
            }
            pf.release(slot);
            self.g.bind();
            return Ok(done);
        }
        // every store by its tiering index: the main GPU's, then the aux GPUs'
        let new_on_gpu = self.resident(l, e);
        let adapt0 = self.adapt;
        let mut stores: Vec<Option<(&Gpu, &mut crate::experts::GpuExperts, bool)>> =
            std::iter::once(self.exp0.as_mut().map(|s| (&self.g, s, adapt0 > 0))).chain(self.aux.iter_mut().map(|a| Some((&a.g, &mut a.exp, a.adaptive)))).collect();
        let mut started = false;
        match mv.from {
            None => {
                if let (true, Some(Some((g, s, adaptive))), Some(raw)) = (!busy && !new_on_gpu && on_cpu(l, e), stores.get_mut(mv.store), pf.parts(slot)) {
                    // the victim is the CPU's from the next token on: with an arena it has its copy there
                    let copy = self.arena.is_none() || loc_victim == crate::tier::LOC_ARENA;
                    if copy && !*adaptive && s.has(vl, ve) && s.swap_room() > 0 && s.types(vl, ve) == Some(types) && fits(raw, x) {
                        let r = s.begin_swap(g, (vl, ve), (l, e), raw);
                        // whatever happened, a victim that left the table is the CPU's (an error may come after it left)
                        if !s.has(vl, ve) {
                            self.adapt_flags.push((vl * ne + ve, true));
                            t.set_loc(vl, ve, loc_victim);
                        }
                        if s.is_pending(l, e) {
                            self.tier_moves.push(((l, e), slot));
                        }
                        match r {
                            Ok(v) => started = v,
                            Err(err) => {
                                if !s.is_pending(l, e) {
                                    pf.release(slot);
                                }
                                self.g.bind();
                                return Err(err.context("tier: move from the CPU"));
                            }
                        }
                    }
                }
            }
            Some(src) if src != mv.store && src.max(mv.store) < stores.len() => {
                let (lo, hi) = stores.split_at_mut(src.max(mv.store));
                let (a, b) = (&mut lo[src.min(mv.store)], &mut hi[0]);
                let (from, to) = if src < mv.store { (a, b) } else { (b, a) };
                if let (false, Some((gf, sf, af)), Some((gt, st, at)), Some(raw), Some(vraw)) = (busy, from.as_mut(), to.as_mut(), pf.parts(slot), pf.victim_parts(slot)) {
                    // an adaptive store keeps an arena copy of each resident: whoever enters one must have it
                    let copies = (!*at || loc_new == crate::tier::LOC_ARENA) && (!*af || loc_victim == crate::tier::LOC_ARENA);
                    let ready = copies && sf.has(l, e) && st.has(vl, ve) && sf.swap_room() > 0 && st.swap_room() > 0
                        && sf.types(l, e) == Some(types) && st.types(vl, ve) == Some(types) && fits(raw, x) && fits(vraw, v);
                    if ready {
                        // both checks passed on this thread, so the second begin_swap is not refused; it can still fail
                        // on a CUDA error, after either half took its victim out of the table
                        let r1 = st.begin_swap(gt, (vl, ve), (l, e), raw);
                        let r2 = if matches!(r1, Ok(true)) { Some(sf.begin_swap(gf, (l, e), (vl, ve), vraw)) } else { None };
                        let whole = matches!(r2, Some(Ok(true)));
                        // half an exchange: the copy into `to` must not land while (l, e) is still resident in `from`
                        // (two GPUs would compute it); it is dropped and its slot stays unused until the next start
                        let mut cancel_err = None;
                        if !whole && sf.has(l, e) && st.is_pending(l, e) {
                            if let Err(err) = st.cancel_swap(gt, (l, e)) {
                                cancel_err = Some(err);
                            }
                        }
                        // every expert that left a table and is not in flight into the other store is the CPU's
                        // (an in-flight one is computed by the CPU until its commit too)
                        if !st.has(vl, ve) {
                            self.adapt_flags.push((vl * ne + ve, true));
                            t.set_loc(vl, ve, loc_victim);
                        }
                        if !sf.has(l, e) {
                            self.adapt_flags.push((l * ne + e, true));
                            t.set_loc(l, e, loc_new);
                        }
                        if st.is_pending(l, e) {
                            self.tier_moves.push(((l, e), slot));
                        }
                        if sf.is_pending(vl, ve) {
                            self.tier_moves.push(((vl, ve), slot));
                        }
                        let err = match (r1, r2) {
                            (Err(e), _) | (_, Some(Err(e))) => Some(e),
                            (_, Some(Ok(false))) => Some(anyhow::anyhow!("the second half was refused")),
                            _ => None,
                        };
                        if let Some(err) = cancel_err.or(err) {
                            if !self.tier_moves.iter().any(|m| m.1 == slot) {
                                pf.release(slot);
                            }
                            self.g.bind();
                            return Err(err.context(format!("tier: exchange of ({l}, {e}) and ({vl}, {ve})")));
                        }
                        started = whole;
                    }
                }
            }
            Some(_) => {}
        }
        if started {
            t.note_done(&mv);
            self.tier_swaps += 1;
        } else {
            pf.release(slot);
        }
        self.g.bind();
        Ok(started)
    }

    /// `tier_step` for callers that must go on: tiering never fails a user's request. An error is logged and stops
    /// tiering's run-time moves for this run (copies already in flight still commit); the CPU flags it set stay valid.
    fn tier_step_logged(&mut self, idle: bool) -> bool {
        match self.tier_step(idle) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("tier: run-time moves off for this run: {e:#}");
                self.tier_off = true;
                self.g.bind();
                false
            }
        }
    }

    /// While the server is idle (a pause of tier::IDLE_MS): one slice of tiering's moves on the engine thread. Commits
    /// finished copies and starts the next prefetched move (at most one in flight per store) or does one arena move; no
    /// token runs, so a victim's CPU flag is set at once. Returns true while moves remain (the caller comes back at once).
    pub fn tier_idle(&mut self) -> Result<bool> {
        let Some(t) = self.tier else { return Ok(false) };
        if !self.tier_swap || !t.is_idle() {
            return Ok(false);
        }
        self.commit_swaps(false)?;
        let started = self.tier_step_logged(true);
        if let Some(w) = self.worker.as_ref() {
            for (i, v) in self.adapt_flags.drain(..) {
                w.on_cpu[i].store(v, std::sync::atomic::Ordering::Relaxed);
            }
        }
        Ok(started || !self.tier_moves.is_empty())
    }

    /// After a sampled token's sync: its timed layer's expert-kernel time per store and the main GPU's waits, for
    /// tiering's measurements. A failed query only loses the sample: measurement never fails a token.
    fn tier_collect(&mut self) -> Result<()> {
        if self.tier_sample.take().is_none() {
            return Ok(());
        }
        let _ = self.tier_collect_inner();
        self.g.bind();
        Ok(())
    }

    fn tier_collect_inner(&mut self) -> Result<()> {
        let Some(t) = self.tier else { return Ok(()) };
        if let Some([a, b]) = self.tev0 {
            if self.g.done(b)? {
                t.note_gpu_ms(0, self.g.elapsed_ms(a, b)? as f64);
            }
        }
        if let Some(w) = self.twait.clone() {
            if self.g.done(*w.last().unwrap())? {
                let aux: Vec<f64> = (2..w.len()).map(|k| self.g.elapsed_ms(w[k - 1], w[k]).map(|x| x as f64)).collect::<Result<_>>()?;
                t.note_waits(self.g.elapsed_ms(w[0], w[1])? as f64, &aux);
            }
        }
        for (i, x) in self.aux.iter().enumerate() {
            if let Some([a, b]) = x.tev {
                x.g.bind();
                if x.g.done(b)? {
                    t.note_gpu_ms(i + 1, x.g.elapsed_ms(a, b)? as f64);
                }
            }
        }
        self.g.bind();
        Ok(())
    }

    /// DSX_PROF=1: synchronize GPU0 and add the time since `t0` under `name` (prefill profiling)
    pub(crate) fn prof_mark(&mut self, name: &'static str, t0: std::time::Instant) -> Result<()> {
        if self.prof.is_some() && !self.prof_host {
            self.g.sync()?;
            *self.prof.as_mut().unwrap().entry(name).or_default() += t0.elapsed().as_secs_f64();
        }
        Ok(())
    }

    /// DSX_PROF=host: add host time since `t0` under `name`
    fn hmark(&mut self, t0: std::time::Instant, name: &'static str) {
        if self.prof_host {
            *self.prof.as_mut().unwrap().entry(name).or_default() += t0.elapsed().as_secs_f64();
        }
    }

    /// GPU0's stream waits for a handoff flag: a spinning kernel (DSX_SPIN_WAIT) or cuStreamWaitValue32
    fn flag_wait(&self, addr: u64, seq: u32) -> Result<()> {
        if self.spin_wait {
            // the CPU flag's spin records GPU-side handoff time per layer
            let d0 = self.xch_dev;
            let diag = if addr == d0 + crate::handoff::CPU as u64 { d0 + (crate::handoff::DIAG + 16 * ((seq - 1) as usize % self.n_visits())) as u64 } else { 0 };
            self.g.launch(self.k["spin_wait"], (1, 1, 1), 1, 0, &[Arg::P(addr), Arg::I(seq as i32), Arg::P(diag)])
        } else {
            self.g.wait_value(addr, seq)
        }
    }

    /// DSX_EVPROF: record stage `k` of layer `li` on GPU0's stream
    fn ev(&self, li: usize, k: usize) -> Result<()> {
        if self.ev0.is_empty() { Ok(()) } else { self.g.record(self.ev0[li * EV_N + k], false) }
    }

    /// DSX_EVPROF: add this step's per-stage GPU times (events are complete once the logits are downloaded)
    fn ev_collect(&mut self) -> Result<()> {
        if self.ev0.is_empty() {
            return Ok(());
        }
        const N0: [&str; 7] = ["0 layer start -> moe (attn, engram, hc)", "1 router", "2 publish + GPU0 experts", "3 shared expert", "4 wait CPU experts", "5 wait aux GPUs", "6 combine"];
        // (from, to, name) inside stage 0; attention parts split encoder (0-19) / decoder
        const SUB: [(usize, usize, &str); 8] = [(0, 8, "0a engram"), (8, 9, "0b hc+norm"), (9, 11, "0c q"), (11, 12, "0d kv"), (12, 13, "0e compress+indexer"), (13, 14, "0f sparse_attn"), (14, 10, "0g o proj"), (10, 1, "0h hc post/pre+norm")];
        let mut acc = std::collections::BTreeMap::new();
        for li in 0..self.m.cfg.n_layers {
            for &(a, b, name) in &SUB {
                let v = self.g.elapsed_ms(self.ev0[li * EV_N + a], self.ev0[li * EV_N + b])? as f64;
                *acc.entry(name).or_insert(0f64) += v;
                if (12..=14).contains(&a) {
                    let tag: &'static str = match (a, li < 20) { (12, true) => "   enc compress+indexer", (12, false) => "   dec compress+indexer", (13, true) => "   enc sparse_attn", (13, false) => "   dec sparse_attn", (_, true) => "   enc o proj", (_, false) => "   dec o proj" };
                    *acc.entry(tag).or_insert(0f64) += v;
                }
            }
            for k in 0..7 {
                *acc.entry(N0[k]).or_insert(0f64) += self.g.elapsed_ms(self.ev0[li * EV_N + k], self.ev0[li * EV_N + k + 1])? as f64;
            }
            const LW: [&str; 40] = ["w00", "w01", "w02", "w03", "w04", "w05", "w06", "w07", "w08", "w09", "w10", "w11", "w12", "w13", "w14", "w15", "w16", "w17", "w18", "w19", "w20", "w21", "w22", "w23", "w24", "w25", "w26", "w27", "w28", "w29", "w30", "w31", "w32", "w33", "w34", "w35", "w36", "w37", "w38", "w39"];
            if li < 40 {
                *acc.entry(LW[li]).or_insert(0f64) += self.g.elapsed_ms(self.ev0[li * EV_N + 4], self.ev0[li * EV_N + 5])? as f64;
            }
            if li + 1 < self.m.cfg.n_layers {
                *acc.entry("7 combine -> next layer").or_insert(0f64) += self.g.elapsed_ms(self.ev0[li * EV_N + 7], self.ev0[(li + 1) * EV_N])? as f64;
            }
        }
        // aux GPUs: summed over all of them
        for a in &self.aux {
            const N1: [&str; 3] = ["aux: htod", "aux: experts", "aux: dtoh"];
            for li in 0..self.m.cfg.n_layers {
                for k in 0..3 {
                    *acc.entry(N1[k]).or_insert(0f64) += a.g.elapsed_ms(a.ev[li * 4 + k], a.ev[li * 4 + k + 1])? as f64;
                }
                if li + 1 < self.m.cfg.n_layers {
                    *acc.entry("aux: dtoh -> next route").or_insert(0f64) += a.g.elapsed_ms(a.ev[li * 4 + 3], a.ev[(li + 1) * 4])? as f64;
                }
            }
        }
        self.g.bind();
        let p = self.evprof.as_mut().unwrap();
        for (k, v) in acc {
            *p.entry(k).or_default() += v;
        }
        *p.entry("steps").or_default() += 1.0;
        Ok(())
    }

    fn moe_fast(&mut self, li: usize) -> Result<()> {
        let (x, a) = (self.x.ptr, self.a.ptr);
        self.moe_fast_t(li, x, a, 1)
    }

    /// y[t][w.rows] = W x[t] for t <= 8 rows of x (row stride w.cols)
    fn gemv_t(&self, w: &DMat, x: u64, y: u64, t: usize) -> Result<()> {
        self.gemv_rows_t(w, 0, w.rows, x, y, t)
    }

    /// seconds the CPU expert worker has spent computing (0 without a worker)
    pub fn cpu_busy_s(&self) -> f64 {
        self.worker.as_ref().map_or(0.0, |w| w.busy_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9)
    }

    /// per layer (GPU publish -> CPU sees picks, CPU flag store -> GPU sees it) in microseconds, averaged; the two
    /// clocks (GPU globaltimer, CPU wall clock) may be offset, which shifts the legs in opposite directions
    pub fn handoff_legs_us(&self) -> Vec<(f64, f64)> {
        let (Some(w), Some(x)) = (self.worker.as_ref(), self.xch) else { return vec![] };
        (0..self.m.cfg.n_layers)
            .map(|l| {
                let a = &w.leg1_ns[l];
                let (s1, n1) = (a[0].load(std::sync::atomic::Ordering::Relaxed) as i64, a[1].load(std::sync::atomic::Ordering::Relaxed).max(1) as f64);
                let d = unsafe { std::slice::from_raw_parts(x.at::<u64>(crate::handoff::DIAG + 16 * l), 2) };
                (s1 as f64 / n1 / 1e3, d[0] as i64 as f64 / (d[1].max(1) as f64) / 1e3)
            })
            .collect()
    }

    /// routed picks so far and how many the CPU computed
    pub fn cpu_picks(&self) -> (u64, u64) {
        self.worker.as_ref().map_or((0, 0), |w| (w.picks[0].load(std::sync::atomic::Ordering::Relaxed), w.picks[1].load(std::sync::atomic::Ordering::Relaxed)))
    }

    /// CPU worker [idle, prep, forward] seconds
    pub fn cpu_split_s(&self) -> [f64; 3] {
        self.worker.as_ref().map_or([0.0; 3], |w| std::array::from_fn(|i| w.split_ns[i].load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9))
    }

    fn bonus_ptr(&self, li: usize) -> u64 {
        self.bonus.as_ref().map_or(0, |b| b.ptr + (li * self.m.cfg.n_experts * 4) as u64)
    }

    fn gemv(&self, w: &DMat, x: u64, y: u64) -> Result<()> {
        self.gemv_rows(w, 0, w.rows, x, y)
    }

    /// rows [r0, r0 + n) of w
    fn gemv_rows(&self, w: &DMat, r0: usize, n: usize, x: u64, y: u64) -> Result<()> {
        self.gemv_rows_t(w, r0, n, x, y, 1)
    }

    fn gemv_rows_t(&self, w: &DMat, r0: usize, n: usize, x: u64, y: u64, t: usize) -> Result<()> {
        if w.q6.is_some() {
            return self.gemv_rows_q6(w, r0, n, x, y, t);
        }
        self.gemv_rows_ld(w, r0, n, x, w.cols, y, n, t)
    }

    /// Q6: 8 lanes per row (gemv_q6s8, 64 rows per block) for many rows of short k: more chunks per lane, and
    /// k / 32 need not split over 32 lanes (3090: q_b 32768 x 1280 85 -> 71 us, o_a 8 x 1024 x 4096 58 -> 48 us; o_b,
    /// the head and small matrices stay on 32 lanes)
    fn q6_s8(n: usize, k: usize) -> bool {
        n >= 4096 && k <= 4096 && (k / 32) % 8 == 0
    }

    /// rows from which Q5_K planes use the 4-row kernel (gemv_q5p4); Q6: from 512 rows (gemv_q6g4)
    const PLANES_R4_MIN: usize = 2048;

    fn gemv_rows_q6(&self, w: &DMat, r0: usize, n: usize, x: u64, y: u64, t: usize) -> Result<()> {
        let ([lo, hi, sc, d], kn, _) = w.planes(r0);
        let k = w.cols;
        // 4 rows per warp once there are enough rows to fill the GPU (fewer blocks hurt small matrices)
        let r4 = if kn == "gemv_q6p" { n >= 512 } else { n >= Self::PLANES_R4_MIN };
        let (kn, rpb) = if kn == "gemv_q6p" && Self::q6_s8(n, k) {
            ("gemv_q6s8", 64)
        } else if r4 {
            (if kn == "gemv_q6p" { "gemv_q6g4" } else { "gemv_q5p4" }, 16)
        } else {
            (kn, 4)
        };
        self.g.launch(
            self.k[kn],
            ((n as u32).div_ceil(rpb), 1, 1),
            128,
            0,
            // gemv_q6g's trailing (rows per group, x group stride): one group (the others ignore extra arguments)
            &[Arg::P(lo), Arg::P(x), Arg::P(y), Arg::I(n as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::I(k as i32), Arg::I(n as i32), Arg::P(hi), Arg::P(sc), Arg::P(d), Arg::I(n as i32), Arg::I(0)],
        )
    }

    /// y[t][ldy] (rows r0..r0+n of W) = W x[t][ldx], t <= 8
    #[allow(clippy::too_many_arguments)]
    fn gemv_rows_ld(&self, w: &DMat, r0: usize, n: usize, x: u64, ldx: usize, y: u64, ldy: usize, t: usize) -> Result<()> {
        let kname = match w.ty {
            GType::Q8_0 if w.q8r => "gemv_q8r",
            GType::Q8_0 => "gemv_q8_0",
            GType::F16 => "gemv_f16",
            GType::BF16 => "gemv_bf16",
            GType::F32 => "gemv_f32",
            // converted from an F16 copy (DSX_ENGRAM_FP8; checkpoint FP8 weights quantize activations): gemv_f16's exact
            // arithmetic, bit-identical to the F16 path
            GType::Fp8B32 if !w.act_fp8 => "gemv_fp8b32_o",
            GType::Fp8B32 => "gemv_fp8b32",
            GType::Fp4 => "gemv_fp4",
            GType::Q2_0 => "gemv_q2_0",
            GType::Ptq1_0 => "gemv_ptq1_0",
            GType::Q3K => "gemv_q3_k",
            t => bail!("no GPU gemv for {t:?}"),
        };
        let (wp, sp, _) = w.ptrs(r0);
        let x = if w.act_fp8 {
            anyhow::ensure!(ldx == w.cols, "strided GEMV input with FP8 activations");
            self.g.launch(self.k["fake_fp8_copy"], ((((t * w.cols) / 32) as u32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(x), Arg::P(self.actq.ptr), Arg::I((t * w.cols) as i32)])?;
            self.actq.ptr
        } else {
            x
        };
        let cols = w.cols as i32;
        // few rows: one block per row with the warps splitting k (measured faster below ~2K rows)
        let sk = n < 2048 && matches!(kname, "gemv_q8r" | "gemv_f16" | "gemv_bf16" | "gemv_f32");
        let kname = if sk { match kname { "gemv_q8r" => "gemv_q8r_sk", "gemv_f16" => "gemv_f16_sk", "gemv_bf16" => "gemv_bf16_sk", _ => "gemv_f32_sk" } } else { kname };
        // several tokens (verify passes, DSpark drafts): 4 rows per warp share each x load; at 1 row per warp the x reads
        // are T times the weight bytes (the 129K-row head: 3.4 ms for 5 rows). With DSpark only (`q8r4`): it changes the
        // summation order, so prefill chunks without --dspark keep main's numerics
        let kname = if kname == "gemv_q8r" && t > 1 && n % 16 == 0 && self.q8r4 { "gemv_q8r4" } else { kname };
        // one token: gemv_q8r without the MAXT accumulators (bit-identical, more warps per SM)
        let kname = if kname == "gemv_q8r" && t == 1 && self.q8r1 { "gemv_q8r1" } else { kname };
        // one token, few rows: the split-k kernels without MAXT accumulators (bit-identical)
        let kname = match kname {
            "gemv_bf16_sk" if t == 1 && self.sk1 => "gemv_bf16_sk1",
            "gemv_f16_sk" if t == 1 && self.sk1 => "gemv_f16_sk1",
            "gemv_q8r_sk" if t == 1 && self.sk1 => "gemv_q8r_sk1",
            k => k,
        };
        let per_block = if sk { 1 } else if matches!(kname, "gemv_q8r4" | "gemv_fp8b32" | "gemv_fp4") { 16 } else { 4 };
        self.g.launch(
            self.k[kname],
            ((n as u32).div_ceil(per_block), 1, 1),
            128,
            0,
            &[Arg::P(wp), Arg::P(x), Arg::P(y), Arg::I(n as i32), Arg::I(cols), Arg::I(t as i32), Arg::I(ldx as i32), Arg::I(ldy as i32), Arg::P(sp)],
        )
    }

    fn rmsnorm(&self, x: u64, w: &Buf, out: u64, n: usize, round: bool) -> Result<()> {
        let eps = self.m.cfg.eps;
        self.g.launch(
            self.k["rmsnorm"],
            (1, 1, 1),
            1024,
            0,
            &[Arg::P(x), Arg::P(w.ptr), Arg::P(out), Arg::I(n as i32), Arg::I(n as i32), Arg::I(n as i32), Arg::F(eps), Arg::I(round as i32)],
        )
    }

    /// One token: hc_pre with `mixes` (pre weights) into x, then rmsnorm(x, w), in one launch
    fn hc_pre_norm(&self, mixes: &Buf, w: &Buf, round: bool) -> Result<()> {
        let d = self.m.cfg.dim;
        self.g.launch(
            self.k["hc_pre_norm"],
            ((d as u32).div_ceil(1024), 1, 1),
            1024,
            0,
            &[Arg::P(self.h.ptr), Arg::P(mixes.ptr), Arg::P(self.x.ptr), Arg::P(w.ptr), Arg::I(d as i32), Arg::F(self.m.cfg.eps), Arg::I(round as i32)],
        )
    }

    fn rope(&self, x: u64, heads: usize, hd: usize, compressed: bool, pos: usize, inverse: bool) -> Result<()> {
        let c = &self.m.cfg;
        let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
        self.g.launch(
            self.k["rope"],
            (1, ((heads * c.rope_dim / 2) as u32).div_ceil(256), 1),
            256,
            0,
            &[Arg::P(x), Arg::P(f.ptr), Arg::I(heads as i32), Arg::I(hd as i32), Arg::I(c.rope_dim as i32), Arg::I((heads * hd) as i32), Arg::I(pos as i32), Arg::I(inverse as i32)],
        )
    }

    fn fake_fp8(&self, x: u64, n: usize) -> Result<()> {
        self.g.launch(self.k["fake_fp8"], ((n as u32 / 32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(x), Arg::I(n as i32)])
    }

    fn fake_fp4(&self, x: u64, n: usize, block: usize, e4m3s: bool) -> Result<()> {
        self.g.launch(
            self.k["fake_fp4"],
            ((n as u32 / 32).div_ceil(8), 1, 1),
            256,
            0,
            &[Arg::P(x), Arg::I(n as i32), Arg::I(block as i32), Arg::I(e4m3s as i32)],
        )
    }

    fn store_bf16(&self, x: u64, dst: u64, n: usize) -> Result<()> {
        self.g.launch(self.k["store_bf16"], ((n as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(x), Arg::P(dst), Arg::I(n as i32)])
    }

    /// Gather this token's Engram rows for every engram layer into `out` ([layer][rows][dim] f32), all rows in
    /// parallel (each is a random 264-byte read from the mmapped table). Runs on a helper thread while layer 0 runs.
    fn prefetch_into(m: &Model, hist: &[i64], out: &mut [f32]) -> Result<()> {
        let c = &m.cfg;
        let Some(tabs) = m.engram.as_ref() else { return Ok(()) };
        let hd = c.engram_dim;
        let per = (c.engram_ngram - 1) * c.engram_heads;
        for eidx in 0..c.engram_layers.len() {
            let tab = tabs.layer(eidx, hd)?;
            let tab = &tab;
            let ids = m.engram_hashes_for(hist, eidx);
            let off = eidx * per * hd;
            // 8 plain threads (not rayon: its pool shares cores with the spinning CPU-expert workers); uncached rows
            // are NVMe reads, so the parallelism is what hides them behind layer 0
            let rows: Vec<(usize, &mut [f32])> = ids.iter().map(|&r| r as usize).zip(out[off..off + per * hd].chunks_mut(hd)).collect();
            let mut groups: Vec<Vec<(usize, &mut [f32])>> = (0..8).map(|_| vec![]).collect();
            for (i, r) in rows.into_iter().enumerate() {
                groups[i % 8].push(r);
            }
            std::thread::scope(|sc| {
                for grp in groups {
                    sc.spawn(move || {
                        crate::cpu::pool::pin_to_set(&crate::cpu::pool::topology().aux);
                        for (row, o) in grp {
                            tab.row(row, o);
                        }
                    });
                }
            });
        }
        Ok(())
    }

    fn engram(&mut self, li: usize, eidx: usize) -> Result<()> {
        // rows were staged by prefetch_into (joined before the first engram layer); copy in stream order
        let c = &self.m.cfg;
        let n = (c.engram_ngram - 1) * c.engram_heads * c.engram_dim;
        let hb = self.eng_host.as_mut_slice::<f32>();
        let off = eidx * n;
        self.g.htod(self.tmp2.ptr, &hb[off..off + n])?;
        let l = &self.layers[li];
        self.gemv(l.engram_kv.as_ref().unwrap(), self.tmp2.ptr, self.tmp.ptr)?;
        self.g.launch(
            self.k["engram_gate"],
            (c.hc as u32, 1, 1),
            1024,
            0,
            &[Arg::P(self.h.ptr), Arg::P(self.tmp.ptr), Arg::P(l.engram_qk.as_ref().unwrap().ptr), Arg::I(c.dim as i32), Arg::F(c.eps)],
        )
    }

    /// The sublayer's hc mixes into `out` on the par stream, beside the main stream's attention or MoE: they read h as
    /// it is now and are first needed by the hc_post after that work. `hc_join_main` must run before the main stream
    /// next writes h or reads `out`.
    fn hc_mixes(&self, fnw: &(DMat, Buf, Buf), out: &Buf) -> Result<()> {
        let c = &self.m.cfg;
        // dots split 8 ways for more blocks, then the per-token reduction
        let part = self.hc_part.ptr;
        self.g.par_after_main(self.hc_fork)?;
        self.g.launch_par(self.k["hc_part"], (25, 1, 8), 256, 0, &[Arg::P(fnw.0.buf.ptr), Arg::P(self.h.ptr), Arg::P(part), Arg::I((c.hc * c.dim) as i32), Arg::I(8)])?;
        self.g.launch_par(self.k["hc_reduce_finish"], (1, 1, 1), 32, 0, &[Arg::P(part), Arg::P(out.ptr), Arg::I((c.hc * c.dim) as i32), Arg::I(8), Arg::F(c.eps), Arg::P(fnw.1.ptr), Arg::P(fnw.2.ptr), Arg::F(c.hc_eps), Arg::I(c.sinkhorn_iters as i32)])?;
        self.g.record_par(self.hc_join)
    }

    /// the main stream waits for the last `hc_mixes`
    fn hc_join_main(&self) -> Result<()> {
        self.g.wait(self.hc_join, false)
    }

    fn attention(&mut self, li: usize) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let t = self.pos;
        let (hd, nh) = (c.head_dim, c.n_heads);
        let ratio = m.layers[li].ratio;
        let compressed = ratio > 0;
        let l = &self.layers[li];
        // the loop adapter's LoRA on this visit (wq_a, wkv, wq_b, wo_a, wo_b): the fused epilogues they would sit inside
        // are skipped
        let lora = self.cur_lora;
        let d = c.dim;
        self.gemv(&l.q_a, self.x.ptr, self.qr.ptr)?;
        if let Some(lo) = &lora {
            self.lora_add(&lo.wq_a, self.x.ptr, d, false, self.qr.ptr, c.q_lora, 1, looped::Z_WQA, lo.scale)?;
        }
        self.rmsnorm(self.qr.ptr, &l.q_a_norm, self.qr.ptr, c.q_lora, true)?;
        // DSX_PAR_ATTN: the kv / compressor / indexer branch (inputs x and qr, needed first by sparse attention) runs on the
        // par stream while the main stream runs q_b; joined before sparse attention
        let par_attn = self.par_attn;
        if par_attn {
            self.g.par_after_main(self.attn_fork)?;
        }
        // q_b's RoPE in the GEMV's epilogue (gemv_q8r1_rope) when q_b is the one-row-per-warp Q8_0 one
        let qb = &l.q_b;
        // off by default (DSX_QB_ROPE=1): on sm_86 its rotation differs from rope by 1 ulp in ~700 of 4096 values
        // (bench/qb_rope.cu on the 3090; exact on the 5090), and window 35's adapt-0 KL moved 0.160876 -> 0.170395
        if lora.is_none() && self.qb_rope && self.fuse3 && self.q8r1 && qb.ty == GType::Q8_0 && qb.q8r && !qb.act_fp8 && qb.rows >= 2048 && qb.rows % 4 == 0 && hd % 4 == 0 {
            let (wp, sp, _) = qb.ptrs(0);
            let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
            self.g.launch(self.k["gemv_q8r1_rope"], ((qb.rows / 4) as u32, 1, 1), 128, 0, &[Arg::P(wp), Arg::P(self.qr.ptr), Arg::P(self.q.ptr), Arg::I(qb.rows as i32), Arg::I(qb.cols as i32), Arg::P(sp), Arg::P(f.ptr), Arg::I(hd as i32), Arg::I(c.rope_dim as i32), Arg::I(t as i32)])?;
        } else {
            self.gemv(&l.q_b, self.qr.ptr, self.q.ptr)?;
            if let Some(lo) = &lora {
                self.lora_add(&lo.wq_b, self.qr.ptr, c.q_lora, false, self.q.ptr, nh * hd, 1, looped::Z_WQB, lo.scale)?;
            }
            self.rope(self.q.ptr, nh, hd, compressed, t, false)?;
        }
        self.ev(li, 11)?;
        if par_attn {
            // every launch below goes to the par stream until the swap back
            std::mem::swap(&mut self.g.stream, &mut self.g.par);
        }
        let l = &self.layers[li];
        self.gemv(&l.kv, self.x.ptr, self.kvv.ptr)?;
        if let Some(lo) = &lora {
            self.lora_add(&lo.wkv, self.x.ptr, d, false, self.kvv.ptr, hd, 1, looped::Z_WKV, lo.scale)?;
        }
        let w = c.window;
        // rmsnorm + rope + fake FP8 + bf16 into the window slot, one launch
        let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
        self.g.launch(self.k["kv_norm_rope_store"], (1, 1, 1), 1024, 0, &[Arg::P(self.kvv.ptr), Arg::P(l.kv_norm.ptr), Arg::I(hd as i32), Arg::F(c.eps), Arg::P(f.ptr), Arg::I(c.rope_dim as i32), Arg::I(t as i32), Arg::P(l.window.ptr + ((t % w) * hd * 2) as u64)])?;
        self.ev(li, 12)?;
        let mut n_comp_rows = 0usize;
        if compressed {
            let compress_len = (t + 1) / ratio;
            let is_src = c.kv_sources.contains(&li);
            let mut have_latent = false;
            if is_src {
                let l = &self.layers[li];
                if ratio == 1 {
                    self.gemv(l.comp_kv.as_ref().unwrap(), self.x.ptr, self.lat.ptr)?;
                    self.rmsnorm(self.lat.ptr, l.comp_norm.as_ref().unwrap(), self.lat.ptr, hd, false)?;
                    have_latent = true;
                } else {
                    let (ks, ss) = l.comp_state.as_ref().unwrap();
                    let slot = t % ratio;
                    self.gemv(l.comp_kv.as_ref().unwrap(), self.x.ptr, ks.ptr + (slot * hd * 4) as u64)?;
                    self.gemv(l.comp_gate.as_ref().unwrap(), self.x.ptr, ss.ptr + (slot * hd * 4) as u64)?;
                    if (t + 1) % ratio == 0 {
                        self.g.launch(self.k["compress_pool"], (1, 1, 1), 512, 0, &[Arg::P(ks.ptr), Arg::P(ss.ptr), Arg::P(self.lat.ptr), Arg::I(ratio as i32), Arg::I(hd as i32)])?;
                        self.rmsnorm(self.lat.ptr, l.comp_norm.as_ref().unwrap(), self.lat.ptr, hd, false)?;
                        have_latent = true;
                    }
                }
                self.comp_src = li;
            }
            if c.index_sources.contains(&li) {
                if compress_len == 0 {
                    self.topk_k = 0;
                } else {
                    self.indexer(li, have_latent)?;
                }
            }
            if have_latent {
                let l = &self.layers[li];
                self.rope(self.lat.ptr, 1, hd, true, t + 1 - ratio, false)?;
                self.fake_fp4(self.lat.ptr, hd, 16, true)?;
                let n = l.n_comp;
                self.store_bf16(self.lat.ptr, l.comp_cache.as_ref().unwrap().ptr + (n * hd * 2) as u64, hd)?;
                self.layers[li].n_comp += 1;
            }
            n_comp_rows = self.topk_k;
        }
        if par_attn {
            std::mem::swap(&mut self.g.stream, &mut self.g.par);
            self.g.record_par(self.attn_join)?;
            self.g.wait(self.attn_join, false)?;
        }
        self.ev(li, 13)?;
        let l = &self.layers[li];
        let comp_ptr = if n_comp_rows > 0 { self.layers[self.comp_src].comp_cache.as_ref().unwrap().ptr } else { 0 };
        // the merge, the inverse RoPE and fake FP8 in one launch (sparse_attn_merge_rf) when the shapes fit it
        let fuse3 = self.fuse3 && hd == 512 && std::env::var_os("DSX_OLD_ATTN").is_none() && lora.is_none();
        if fuse3 {
            let s = (w + n_comp_rows).div_ceil(32);
            anyhow::ensure!(s <= ATTN_SPLITS, "attention over {} rows: more than {ATTN_SPLITS} tiles", w + n_comp_rows);
            let scale = 1.0 / (hd as f32).sqrt();
            self.g.launch(self.k["sparse_attn_tile"], (1, (nh / 16) as u32, s as u32), 256, 0, &[Arg::P(self.q.ptr), Arg::P(l.window.ptr), Arg::P(self.tokp.ptr), Arg::I(w as i32), Arg::P(comp_ptr), Arg::P(self.comp_idx.ptr), Arg::I(n_comp_rows as i32), Arg::P(self.attn_part.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(scale)])?;
            self.ev(li, 14)?;
            let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
            self.g.launch(self.k["sparse_attn_merge_rf"], (1, nh as u32, 1), (hd / 2) as u32, 0, &[Arg::P(self.attn_part.ptr), Arg::I(s as i32), Arg::P(l.sinks.ptr), Arg::P(self.o.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::P(f.ptr), Arg::I(c.rope_dim as i32), Arg::I(t as i32)])?;
        } else {
            self.sparse_attn_small(1, self.q.ptr, l.window.ptr, self.tokp.ptr, w, comp_ptr, self.comp_idx.ptr, n_comp_rows, l.sinks.ptr, self.o.ptr)?;
            self.ev(li, 14)?;
            self.rope(self.o.ptr, nh, hd, compressed, t, true)?;
            if let Some(lo) = &lora {
                // wo_a's LoRA reads the attention output before its FP8 rounding (the adapter's grouped input)
                self.lora_down(&lo.wo_a, self.o.ptr, nh * hd, false, 1, looped::Z_WOA)?;
            }
            self.fake_fp8(self.o.ptr, nh * hd)?;
        }
        let gsz = nh * hd / c.o_groups;
        // wo_a's bf16 rounding inside the GEMV (gemv_q8g_bf) when it is the Q8_0 one
        let rounded = l.o_a.q8r && self.fuse2 && lora.is_none();
        if l.o_a.q8r {
            let (wp, sp, _) = l.o_a.ptrs(0);
            self.g.launch(self.k[if rounded { "gemv_q8g_bf" } else { "gemv_q8g" }], (((c.o_groups * c.o_lora) as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(wp), Arg::P(self.o.ptr), Arg::P(self.r.ptr), Arg::I((c.o_groups * c.o_lora) as i32), Arg::I(gsz as i32), Arg::I(c.o_lora as i32), Arg::I(gsz as i32), Arg::P(sp)])?;
        } else if l.o_a.q6.is_some() && l.o_a.ty != GType::Q5K && c.o_lora % 16 == 0 {
            // 6-bit planes: every group in one launch (group gi's rows read o's slice gi)
            let ([lo, hi, sc, d], _, _) = l.o_a.planes(0);
            let rows = c.o_groups * c.o_lora;
            let (kn, rpb) = if Self::q6_s8(rows, gsz) { ("gemv_q6s8", 64) } else { ("gemv_q6g4", 16) };
            self.g.launch(
                self.k[kn],
                ((rows as u32).div_ceil(rpb), 1, 1),
                128,
                0,
                &[Arg::P(lo), Arg::P(self.o.ptr), Arg::P(self.r.ptr), Arg::I(rows as i32), Arg::I(gsz as i32), Arg::I(1), Arg::I(gsz as i32), Arg::I(rows as i32), Arg::P(hi), Arg::P(sc), Arg::P(d), Arg::I(c.o_lora as i32), Arg::I(gsz as i32)],
            )?;
        } else {
            for gi in 0..c.o_groups {
                self.gemv_rows(&l.o_a, gi * c.o_lora, c.o_lora, self.o.ptr + (gi * gsz * 4) as u64, self.r.ptr + (gi * c.o_lora * 4) as u64)?;
            }
        }
        if let Some(lo) = &lora {
            self.lora_up(&lo.wo_a, self.r.ptr, c.o_groups * c.o_lora, 1, looped::Z_WOA, lo.scale)?;
        }
        if !rounded {
            self.g.launch(self.k["round_bf16"], (((c.o_groups * c.o_lora) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(self.r.ptr), Arg::I((c.o_groups * c.o_lora) as i32)])?;
        }
        // o_b with the attention half's hc_post in its epilogue (gemv_q8r1_post)
        let ob = &l.o_b;
        if let Some(lo) = &lora {
            self.gemv(&l.o_b, self.r.ptr, self.a.ptr)?;
            return self.lora_add(&lo.wo_b, self.r.ptr, c.o_groups * c.o_lora, false, self.a.ptr, d, 1, looped::Z_WOB, lo.scale);
        }
        if self.fuse4 && self.q8r1 && ob.ty == GType::Q8_0 && ob.q8r && !ob.act_fp8 && ob.rows >= 2048 && ob.rows == c.dim {
            let (wp, sp, _) = ob.ptrs(0);
            let (rows, cols) = (ob.rows, ob.cols);
            self.hc_join_main()?;
            self.g.launch(self.k["gemv_q8r1_post"], ((rows as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(wp), Arg::P(self.r.ptr), Arg::P(self.a.ptr), Arg::I(rows as i32), Arg::I(cols as i32), Arg::P(sp), Arg::P(self.h.ptr), Arg::P(self.mix_a.ptr)])?;
            self.post_attn_done = true;
            return Ok(());
        }
        self.gemv(&l.o_b, self.r.ptr, self.a.ptr)
    }

    fn indexer(&mut self, li: usize, have_latent: bool) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let t = self.pos;
        let ratio = m.layers[li].ratio;
        let (id, nh) = (c.idx_dim, c.idx_heads);
        let owns_k = c.kv_sources.contains(&li);
        if owns_k {
            if have_latent {
                let l = &self.layers[li];
                self.gemv(l.idx_k.as_ref().unwrap(), self.lat.ptr, self.tmp.ptr)?;
                self.rmsnorm(self.tmp.ptr, l.idx_k_norm.as_ref().unwrap(), self.tmp.ptr, id, false)?;
                self.rope(self.tmp.ptr, 1, id, true, t + 1 - ratio, false)?;
                self.fake_fp4(self.tmp.ptr, id, 32, false)?;
                let n = l.n_idx;
                self.store_bf16(self.tmp.ptr, l.idx_cache.as_ref().unwrap().ptr + (n * id * 2) as u64, id)?;
                self.layers[li].n_idx += 1;
            }
            self.idxk_src = li;
        }
        let l = &self.layers[li];
        self.gemv(l.idx_q_b.as_ref().unwrap(), self.qr.ptr, self.iq.ptr)?;
        self.rope(self.iq.ptr, nh, id, true, t, false)?;
        self.fake_fp4(self.iq.ptr, nh * id, 32, false)?;
        self.gemv(l.idx_proj.as_ref().unwrap(), self.x.ptr, self.iw.ptr)?;
        let wscale = (id as f32).powf(-0.5) * (nh as f32).powf(-0.5);
        self.g.launch(self.k["scale_bf16"], (1, 1, 1), 32, 0, &[Arg::P(self.iw.ptr), Arg::I(nh as i32), Arg::F(wscale)])?;
        let end = (t + 1) / ratio;
        let nvis = self.tokp.ptr + 4 * (c.window + if ratio == 1 { 0 } else { 1 }) as u64;
        let kc = self.layers[self.idxk_src].idx_cache.as_ref().unwrap().ptr;
        let vector = self.vector_index && (nh, id) == (32, 128) && self.iq.ptr % 16 == 0 && kc % 8 == 0;
        let compact = self.compact_index.as_ref().filter(|_| end > crate::topk::CHUNK);
        if let Some((ids, pairs)) = compact.filter(|_| li > c.cand_layer) {
            self.g.launch(
                self.k[if vector { "indexer_compact_vec" } else { "indexer_compact" }],
                (c.cand_blocks as u32, 1, 1),
                256,
                0,
                &[Arg::P(self.iq.ptr), Arg::P(kc), Arg::P(self.iw.ptr), Arg::P(pairs.ptr), Arg::P(nvis), Arg::I(end as i32), Arg::P(ids.ptr)],
            )?;
            self.topk.packed_positions(&self.g, pairs.ptr, c.idx_topk, self.comp_idx.ptr)?;
            self.topk_k = c.idx_topk;
            return Ok(());
        }
        let bf16 = self.bf16_index && li <= c.cand_layer && (nh, id) == (32, 128) && kc % 32 == 0;
        let fused = bf16 && li == c.cand_layer && c.cand_block == 8 && end.div_ceil(8) > crate::topk::BMAX_SPLIT;
        if bf16 {
            let maxima = if fused { self.topk_scratch.ptr } else { 0 };
            let (kernel, blocks) = if self.parallel_tail && end >= 16384 {
                // Full tiles use four warps per block. Reserve a separate block for any partial tile.
                ("indexer_score_bf16_parallel", (end & !15).div_ceil(64) + usize::from(end % 16 != 0))
            } else {
                ("indexer_score_bf16", end.div_ceil(64))
            };
            self.g.launch(
                self.k[kernel],
                (blocks as u32, 1, 1),
                128,
                0,
                &[Arg::P(self.iq.ptr), Arg::P(kc), Arg::P(self.iw.ptr), Arg::P(self.score.ptr), Arg::P(nvis), Arg::I(end as i32), Arg::P(maxima)],
            )?;
        } else {
            self.g.launch(
                self.k[if vector { "indexer_score_vec" } else { "indexer_score" }],
                ((end as u32).div_ceil(8), 1, 1),
                256,
                0,
                &[Arg::P(self.iq.ptr), Arg::P(kc), Arg::P(self.iw.ptr), Arg::P(self.score.ptr), Arg::P(nvis), Arg::I(end as i32), Arg::I(nh as i32), Arg::I(id as i32)],
            )?;
        }
        let rows = crate::topk::Rows { scores: self.score.ptr, lds: end, rows: 1, ns: 0, n_max: end };
        if li == c.cand_layer {
            if let Some((ids, _)) = compact {
                if fused {
                    self.topk.block_ids_from_maxima(&self.g, &rows, ids.ptr, self.topk_scratch.ptr)?;
                } else {
                    self.topk.block_ids(&self.g, &rows, ids.ptr, self.topk_scratch.ptr)?;
                }
            } else if fused {
                self.topk.blocks_from_maxima(&self.g, &rows, 8, c.cand_blocks, self.keep.ptr, end.div_ceil(8), self.topk_scratch.ptr)?;
            } else {
                self.topk.blocks(&self.g, &rows, c.cand_block, c.cand_blocks, self.keep.ptr, end.div_ceil(c.cand_block), self.topk_scratch.ptr)?;
            }
        }
        let mask = if li > c.cand_layer { self.keep.ptr } else { 0 };
        self.topk.topk(&self.g, &rows, c.idx_topk, mask, end.div_ceil(c.cand_block), c.cand_block, self.comp_idx.ptr, c.idx_topk, self.topk_scratch.ptr)?;
        self.topk_k = c.idx_topk.min(end);
        Ok(())
    }

    #[allow(dead_code)]
    fn indexer_cpu_topk(&mut self, li: usize, end: usize) -> Result<()> {
        let c = &self.m.cfg;
        let mut score: Vec<f32> = self.g.download(self.score.ptr, end)?;
        // top-k on the CPU for now (the same selection as the reference)
        if li == c.cand_layer {
            let bs = c.cand_block;
            let nb = end.div_ceil(bs);
            let mut bscore: Vec<f32> = (0..nb).map(|b| score[b * bs..((b + 1) * bs).min(end)].iter().cloned().fold(f32::NEG_INFINITY, f32::max)).collect();
            bscore[(end - 1) / bs] = f32::INFINITY;
            let mut order: Vec<usize> = (0..nb).collect();
            order.sort_by(|&a, &b| bscore[b].partial_cmp(&bscore[a]).unwrap());
            let mut keep = vec![false; end];
            for &b in order.iter().take(c.cand_blocks.min(nb)) {
                if bscore[b] > f32::NEG_INFINITY {
                    for i in b * bs..((b + 1) * bs).min(end) {
                        keep[i] = true;
                    }
                }
            }
            self.candidates = keep;
        } else if li > c.cand_layer {
            for (s, v) in score.iter_mut().enumerate() {
                if !self.candidates.get(s).copied().unwrap_or(false) {
                    *v = f32::NEG_INFINITY;
                }
            }
        }
        let k = c.idx_topk.min(end);
        let mut order: Vec<usize> = (0..end).collect();
        order.sort_by(|&a, &b| score[b].partial_cmp(&score[a]).unwrap().then(a.cmp(&b)));
        let mut idx: Vec<usize> = order[..k].to_vec();
        idx.sort();
        let rows: Vec<i32> = idx.iter().map(|&i| if score[i] > f32::NEG_INFINITY { i as i32 } else { -1 }).collect();
        self.g.htod_sync(self.comp_idx.ptr, &rows)?;
        self.topk_k = rows.len();
        Ok(())
    }

    fn moe(&mut self, li: usize) -> Result<()> {
        anyhow::ensure!(!self.m.cfg.expert_rot[li], "layer {li}: rotated experts run on the handoff path only (the serial reference path doesn't rotate)");
        // router + shared expert on the GPU; routed experts on the CPU (reference matvec for now)
        let m = self.m;
        let c = &m.cfg;
        let d = c.dim;
        let l = &self.layers[li];
        self.gemv(&l.gate_w, self.x.ptr, self.tmp.ptr)?;
        let idx_buf = self.tmp2.ptr; // [k] i32 then [k] f32
        self.g.launch(self.k["router_topk"], (1, 1, 1), 32, 0, &[Arg::P(self.tmp.ptr), Arg::P(l.gate_bias.ptr), Arg::P(idx_buf), Arg::P(idx_buf + 64), Arg::I(c.n_experts as i32), Arg::I(c.top_k as i32), Arg::F(c.route_scale), Arg::P(self.bonus_ptr(li))])?;
        // shared expert
        let inter = c.inter;
        let (g_ptr, u_ptr, hm) = (self.tmp.ptr, self.tmp.ptr + (inter * 4) as u64, self.tmp.ptr + (2 * inter * 4) as u64);
        self.gemv(&l.sh_gate, self.x.ptr, g_ptr)?;
        self.gemv(&l.sh_up, self.x.ptr, u_ptr)?;
        self.g.launch(self.k["swiglu"], ((inter as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(g_ptr), Arg::P(u_ptr), Arg::I(inter as i32), Arg::P(0), Arg::P(hm), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
        self.gemv(&l.sh_down, hm, self.a.ptr)?;
        // routed experts on the CPU
        let sel: Vec<i32> = self.g.download(idx_buf, c.top_k)?;
        if std::env::var_os("DSX_ROUTES").is_some() && self.pos < 4 {
            eprintln!("gpu p{} l{li} {:?}", self.pos, sel);
        }
        if let Ok(path) = std::env::var("DSX_LOG_ROUTES") {
            // one line per (position, layer): the picks, for offline expert-overlap / hotness statistics
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
            writeln!(f, "{} {} {:?}", self.pos, li, sel)?;
        }
        let wts: Vec<f32> = self.g.download(idx_buf + 64, c.top_k)?;
        let x: Vec<f32> = self.g.download(self.x.ptr, d)?;
        let ml = &m.layers[li];
        // split the picks: aux stores, main GPU store, CPU
        let (mut l0, mut l1, mut lc) = (vec![], vec![vec![]; self.aux.len()], vec![]);
        for (j, &e) in sel.iter().enumerate() {
            let e = e as usize;
            if let Some(i) = self.aux.iter().position(|a| a.exp.has(li, e)) {
                l1[i].push((e, wts[j]));
            } else if self.exp0.as_ref().is_some_and(|s| s.has(li, e)) {
                l0.push((e, wts[j]));
            } else {
                lc.push((e, wts[j]));
            }
        }
        self.n_routed[0] += l0.len();
        self.n_routed[1] += l1.iter().map(|v| v.len()).sum::<usize>();
        self.n_routed[2] += lc.len();
        let mut out1 = vec![vec![0f32; d]; self.aux.len()];
        for ((a, li1), o1) in self.aux.iter().zip(&l1).zip(out1.iter_mut()) {
            if !li1.is_empty() {
                a.g.htod(a.exp.x.ptr, &x)?;
                a.exp.run(&a.g, li, li1, a.exp.x.ptr, a.exp.out.ptr)?;
                a.g.dtoh(o1, a.exp.out.ptr)?;
            }
        }
        if !l0.is_empty() {
            self.exp0.as_ref().unwrap().run(&self.g, li, &l0, self.x.ptr, self.out0.ptr)?;
        }
        let mut y = vec![0f32; d];
        let te = std::time::Instant::now();
        if let Some(cm) = self.cpu_moe.as_mut() {
            let ex: Vec<crate::cpu::moe::ExpertW> = lc
                .iter()
                .map(|&(e, _)| {
                    let x = &ml.experts[e];
                    crate::cpu::moe::ExpertW { gu: x.gate.ty, gate: x.gate.bytes(), up: x.up.bytes(), dn: x.down.ty, down: x.down.bytes() }
                })
                .collect();
            let w: Vec<f32> = lc.iter().map(|&(_, w)| w).collect();
            cm.forward(&ex, d, &x, 1, &w, &mut y);
        } else {
            for &(e, wt) in &lc {
                let ex = &ml.experts[e];
                let mut gv = vec![0f32; inter];
                let mut uv = vec![0f32; inter];
                matvec(&ex.gate, &x, &mut gv);
                matvec(&ex.up, &x, &mut uv);
                let lim = c.swiglu_limit;
                let hmid: Vec<f32> = gv.iter().zip(&uv).map(|(&g, &u)| round_bf16(silu(g.min(lim)) * u.clamp(-lim, lim) * wt)).collect();
                let mut o = vec![0f32; d];
                matvec(&ex.down, &hmid, &mut o);
                for i in 0..d {
                    y[i] += o[i];
                }
            }
        }
        self.t_experts += te.elapsed().as_secs_f64();
        for (a, li1) in self.aux.iter().zip(&l1) {
            if !li1.is_empty() {
                a.g.sync()?;
            }
        }
        self.g.bind();
        // shared + GPU0 experts are on the device; add the host parts, then bf16 like the reference
        let sh: Vec<f32> = self.g.download(self.a.ptr, d)?;
        let o0: Vec<f32> = if l0.is_empty() { vec![0f32; d] } else { self.g.download(self.out0.ptr, d)? };
        let out: Vec<f32> = (0..d).map(|i| round_bf16(y[i] + sh[i] + o0[i] + out1.iter().map(|o| o[i]).sum::<f32>())).collect();
        self.g.htod_sync(self.a.ptr, &out)?;
        let _ = dot;
        Ok(())
    }

    fn mark(&mut self, t: &mut std::time::Instant, name: &'static str) -> Result<()> {
        if self.prof.is_some() && !self.prof_host {
            self.g.sync()?;
            let e = t.elapsed().as_secs_f64();
            *self.prof.as_mut().unwrap().entry(name).or_default() += e;
            *t = std::time::Instant::now();
        }
        Ok(())
    }

    /// DSpark: from now on every `step` (row 0) and every verify pass (row t per token) copies the residual entering
    /// each of `layers` aside ([layer][MAXT][hc][dim]); `main_hidden` and DsparkGpu::observe_row read it.
    pub fn capture_hidden(&mut self, layers: &[usize]) -> Result<()> {
        let c = &self.m.cfg;
        self.hid_buf = if layers.is_empty() { None } else { Some(self.g.alloc(layers.len() * crate::handoff::MAXT * c.hc * c.dim * 4)?) };
        self.hid_pre = if layers.is_empty() || self.pb.is_none() { None } else { Some(self.g.alloc(layers.len() * c.window * c.hc * c.dim * 4)?) };
        self.hid_pre_span = (0, 0);
        self.hid_layers = layers.to_vec();
        Ok(())
    }

    /// The last step's captured residuals as DSpark's `main_hidden`: per layer the mean over the hc streams, BF16-rounded.
    pub fn main_hidden(&self) -> Result<Vec<f32>> {
        let (c, b) = (&self.m.cfg, self.hid_buf.as_ref().context("capture_hidden not called")?);
        let (d, hc) = (c.dim, c.hc);
        let raw: Vec<f32> = self.g.download(b.ptr, self.hid_layers.len() * crate::handoff::MAXT * hc * d)?;
        Ok(raw
            .chunks(crate::handoff::MAXT * hc * d)
            .map(|c| &c[..hc * d])
            .flat_map(|h| (0..d).map(move |i| crate::numerics::round_bf16((0..hc).map(|k| h[k * d + i]).sum::<f32>() / hc as f32)))
            .collect())
    }

    /// After a speculative verify pass and `keep(k)`: the between-token work `step` does after its logits (expert
    /// exchanges, tiering moves and bookkeeping), so placement keeps adapting while most tokens come from passes.
    pub fn after_pass(&mut self, k: usize) -> Result<()> {
        self.tier_tokens += k as u64;
        if self.adapt > 0 || self.tier_swap {
            self.adapt_commit()?;
            if self.adapt > 0 {
                self.adapt_step()?;
            }
        }
        if self.tier_swap && self.tier_tokens % crate::tier::WORK_MOVE_EVERY < k as u64 {
            self.tier_step_logged(false);
        }
        self.tier_collect()?;
        if let Some(w) = self.worker.as_ref() {
            for (i, v) in self.adapt_flags.drain(..) {
                w.on_cpu[i].store(v, std::sync::atomic::Ordering::Relaxed);
            }
        }
        Ok(())
    }

    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        let t_step = std::time::Instant::now();
        // DSX_ADAPT_EARLY=1: scan and start replacements before the sync (off: window 30 measured the same swap count but
        // CPU picks 22.9 -> 26.2% and KL 0.151 -> 0.159; cause not found yet)
        let early = adapt_early();
        // tiering: time one layer's expert kernels every SAMPLE_EVERY tokens
        self.tier_tokens += 1;
        self.tier_sample = (self.tier.is_some() && self.tier_tokens % crate::tier::SAMPLE_EVERY == 0)
            .then_some((self.tier_tokens / crate::tier::SAMPLE_EVERY) as usize % self.m.cfg.n_layers);
        let r = self.step_inner(token).and_then(|()| {
            let t = std::time::Instant::now();
            if self.adapt > 0 && early {
                self.adapt_step()?;
            }
            self.adapt_s += t.elapsed().as_secs_f64();
            let l = self.g.download::<f32>(self.logits.ptr, self.m.cfg.vocab)?;
            let t = std::time::Instant::now();
            if self.adapt > 0 || self.tier_swap {
                self.adapt_commit()?;
                if self.adapt > 0 && !early {
                    self.adapt_step()?;
                }
            }
            if self.tier_swap && self.tier_tokens % crate::tier::WORK_MOVE_EVERY == 0 {
                self.tier_step_logged(false);
            }
            self.tier_collect()?;
            if let Some(w) = self.worker.as_ref() {
                for (i, v) in self.adapt_flags.drain(..) {
                    w.on_cpu[i].store(v, std::sync::atomic::Ordering::Relaxed);
                }
            }
            self.adapt_s += t.elapsed().as_secs_f64();
            Ok(l)
        });
        if let Ok(l) = &r {
            if l.iter().any(|v| !v.is_finite()) && !self.warned_nan {
                self.warned_nan = true;
                eprintln!("warning: non-finite logits at position {} (token {token}); the routers fall back to valid experts", self.pos);
            }
        }
        if r.is_ok() {
            self.ev_collect()?;
            if let Some(pg) = self.pregate.as_ref() {
                let (nl, ne, k) = (self.m.cfg.n_layers, self.m.cfg.n_experts, self.m.cfg.top_k);
                let v: Vec<i32> = self.g.download(pg.ptr, nl * 16)?;
                for l in 1..nl {
                    let (pred, act) = (&v[l * 16..l * 16 + 8], &v[l * 16 + 8..l * 16 + 8 + k]);
                    for &e in act {
                        let cpu = self.worker.as_ref().is_some_and(|w| w.on_cpu[l * ne + e as usize].load(std::sync::atomic::Ordering::Relaxed));
                        let (in6, in8) = (pred[..k].contains(&e), pred.contains(&e));
                        self.pregate_stats[0] += 1;
                        self.pregate_stats[1] += in6 as u64;
                        self.pregate_stats[2] += in8 as u64;
                        self.pregate_stats[3] += cpu as u64;
                        self.pregate_stats[4] += (cpu && in8) as u64;
                    }
                }
            }
        }
        if let Some(p) = self.prof.as_mut() {
            *p.entry("step total").or_default() += t_step.elapsed().as_secs_f64();
        }
        r
    }

    /// Enqueue one token through the head; `step` downloads the logits.
    fn step_inner(&mut self, token: u32) -> Result<()> {
        let t_enq = std::time::Instant::now();
        let m = self.m;
        let c = &m.cfg;
        let d = c.dim;
        self.g.bind();
        if self.pos + 1 > self.max_ctx {
            bail!("context full");
        }
        self.engram_hist.push(c.engram_token_map[token as usize] as i64);
        {
            let t = self.pos;
            let w = c.window;
            let hp = self.tokp_host.as_mut_slice::<i32>();
            let oldest = t % w + 1;
            for (j, i) in (oldest..w).chain(0..oldest).enumerate() {
                hp[j] = if i > t { -1 } else { i as i32 };
            }
            hp[w] = ((t + 1) / 1) as i32;
            hp[w + 1] = ((t + 1) / 2) as i32;
            self.g.htod(self.tokp.ptr, &hp[..w + 2])?;
        }
        let mut e = vec![0f32; d];
        m.embed.dequant(token as usize, &mut e);
        let h: Vec<f32> = (0..c.hc).flat_map(|_| e.iter().cloned()).collect();
        self.g.htod_sync(self.h.ptr, &h)?;
        // pre_mix for layer 0 = one-hot; kept in mix_f[0..4] as the "previous ffn pre"
        let mut pre = vec![0f32; 24];
        pre[0] = 1.0;
        self.g.htod_sync(self.mix_f.ptr, &pre)?;
        // GPU1's work for the token is enqueued after GPU0's layer-0 attention (below): it cannot start before layer 0's
        // router publishes, and enqueueing it first (~0.15 ms of host calls) kept GPU0 idle at the token's start
        let mut aux_pending = self.worker.is_some() && !self.skip_experts;
        // DSX_AUX_LATE=0: enqueue GPU1's token first, as before (window 31: late is +0.35% teacher-forced)
        if aux_pending && std::env::var("DSX_AUX_LATE").is_ok_and(|v| v == "0") {
            aux_pending = false;
            self.enqueue_aux(1)?;
            self.g.bind();
        }
        // Engram rows on persistent threads (DSX_ENGRAM_PERSIST=1) or a helper thread while layer 0 (no engram) is
        // enqueued and runs
        let mut prefetch = if let Some(eg) = &self.eng_gather {
            let th = std::time::Instant::now();
            eg.publish(&self.engram_hist);
            self.hmark(th, "host: engram publish");
            None
        } else {
            let ms: &'static Model = unsafe { std::mem::transmute::<&Model, &'static Model>(m) };
            let hist = self.engram_hist.clone();
            let (ptr, len) = (self.eng_host.host_ptr() as usize, self.eng_host.bytes / 4);
            Some(std::thread::spawn(move || {
                crate::cpu::pool::pin_to_set(&crate::cpu::pool::topology().aux);
                let out = unsafe { std::slice::from_raw_parts_mut(ptr as *mut f32, len) };
                Self::prefetch_into(ms, &hist, out)
            }))
        };
        let mut tm = std::time::Instant::now();
        // the token's walk: every layer once, or with the loop adapter the core once per pass
        for vi in 0..self.n_visits() {
            let (li, pass) = self.visit(vi);
            self.cur_visit = vi;
            self.cur_pass = pass;
            self.cur_lora = self.lp.as_ref().and_then(|g| g.lora(li, pass));
            if let Some(p) = self.lp.as_ref().and_then(|g| g.enters(vi)) {
                // a later pass starts from the anchor and the previous pass's output (the workspace entry)
                self.hc_join_main()?;
                self.loop_enter(p, self.h.ptr, self.mix_f.ptr, 1, 0)?;
            }
            self.ev(li, 0)?;
            if let Some(eidx) = c.engram_layers.iter().position(|&x| x == li) {
                if let Some(j) = prefetch.take() {
                    let tpe = std::time::Instant::now();
                    j.join().map_err(|_| anyhow::anyhow!("engram prefetch thread panicked"))??;
                    if let Some(p) = self.prof.as_mut() {
                        *p.entry("host: engram join wait").or_default() += tpe.elapsed().as_secs_f64();
                    }
                }
                if let Some(eg) = &self.eng_gather {
                    let tpe = std::time::Instant::now();
                    eg.wait(eidx)?;
                    if let Some(p) = self.prof.as_mut() {
                        *p.entry("host: engram join wait").or_default() += tpe.elapsed().as_secs_f64();
                        let (cold, t) = eg.stats(eidx);
                        *p.entry(if eidx == 0 { "host: engram gather, 1st layer" } else { "host: engram gather, later" }).or_default() += t;
                        if eidx + 1 == c.engram_layers.len() {
                            // a count, printed in the ms/token column as rows per token
                            *p.entry("engram rows not cached (n)").or_default() += cold as f64 * 1e-3;
                        }
                    }
                }
                self.engram(li, eidx)?;
                self.mark(&mut tm, "engram")?;
            }
            if let (Some(k), Some(b)) = (self.hid_layers.iter().position(|&x| x == li), self.hid_buf.as_ref()) {
                // DSpark reads the residual entering this layer's attention (after Engram), as the CPU reference
                let row = c.hc * d * 4;
                self.g.dtod(b.ptr + (k * crate::handoff::MAXT * row) as u64, self.h.ptr, row)?;
            }
            self.ev(li, 8)?;
            // attention half: mixes for this sublayer; input collapsed with the previous FFN's pre
            self.hc_pre_norm(&self.mix_f, &self.layers[li].attn_norm, true)?;
            self.hc_mixes(&self.layers[li].hc_attn, &self.mix_a)?;
            self.mark(&mut tm, "hc+norm")?;
            self.ev(li, 9)?;
            let th = std::time::Instant::now();
            if let (Some(pg), true) = (self.pregate.as_ref(), std::env::var("DSX_PREGATE").is_ok_and(|v| v == "2")) {
                // this layer's own router on its attention input (before attention): what a prefetch could know
                let l = &self.layers[li];
                let scratch = pg.ptr + (c.n_layers * 64) as u64;
                self.gemv_t(&l.gate_w, self.x.ptr, self.tmp.ptr, 1)?;
                self.g.launch(self.k["router_topk"], (1, 1, 1), 32, 0, &[Arg::P(self.tmp.ptr), Arg::P(l.gate_bias.ptr), Arg::P(pg.ptr + (li * 64) as u64), Arg::P(scratch + 32), Arg::I(c.n_experts as i32), Arg::I(8), Arg::F(c.route_scale), Arg::P(0)])?;
            }
            self.loop_swap_ring(li, pass);
            let r = self.attention(li);
            self.loop_swap_ring(li, pass);
            r?;
            if aux_pending {
                aux_pending = false;
                self.enqueue_aux(1)?;
                self.g.bind();
            }
            self.ev(li, 10)?;
            self.hmark(th, if li < 20 { "host: attention enc" } else { "host: attention dec" });
            self.mark(&mut tm, "attention")?;
            if !std::mem::take(&mut self.post_attn_done) {
                self.hc_join_main()?;
                self.g.launch(self.k["hc_post_mb"], ((d as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(self.h.ptr), Arg::P(self.a.ptr), Arg::P(self.mix_a.ptr), Arg::I(d as i32)])?;
            }
            // ffn half
            self.hc_pre_norm(&self.mix_a, &self.layers[li].ffn_norm, true)?;
            self.hc_mixes(&self.layers[li].hc_ffn, &self.mix_f)?;
            self.mark(&mut tm, "hc+norm")?;
            let th = std::time::Instant::now();
            if self.worker.is_some() { self.moe_fast(li)?; } else { self.moe(li)?; }
            self.hmark(th, if li < 20 { "host: moe enc" } else { "host: moe dec" });
            self.mark(&mut tm, "moe")?;
            if !std::mem::take(&mut self.post_ffn_done) {
                self.hc_join_main()?;
                self.g.launch(self.k["hc_post_mb"], ((d as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(self.h.ptr), Arg::P(self.a.ptr), Arg::P(self.mix_f.ptr), Arg::I(d as i32)])?;
            }
            if std::env::var_os("DSX_DUMP").is_some() && self.pos < 4 && pass == 0 {
                let h: Vec<f32> = self.g.download(self.h.ptr, c.hc * d)?;
                crate::model::dump("gpu", self.pos, li, &h);
            }
            if let Some(g) = self.lp.as_ref() {
                if vi == g.anchor_visit() {
                    self.hc_join_main()?;
                    self.loop_anchor(self.h.ptr, self.mix_f.ptr, 1)?;
                }
                if g.pass_end(vi) == Some(g.lp.passes - 1) && g.lp.cd_omega != 0.0 {
                    self.hc_join_main()?;
                    self.loop_cd(self.h.ptr, 1, 0)?;
                }
            }
        }
        (self.cur_visit, self.cur_pass, self.cur_lora) = (0, 0, None);
        self.hc_pre_norm(&self.mix_f, &self.out_norm, false)?;
        self.gemv(&self.head, self.x.ptr, self.logits.ptr)?;
        self.pos += 1;
        self.seq_base += self.n_visits() as u32;
        if let Some(p) = self.prof.as_mut() {
            *p.entry("host: enqueue (no-prof only)").or_default() += t_enq.elapsed().as_secs_f64();
        }
        Ok(())
    }
}

fn adapt_early() -> bool {
    std::env::var("DSX_ADAPT_EARLY").is_ok_and(|v| v == "1")
}

/// most 32-row tiles of the small-T attention (window 128 + top-512 = 20)
const ATTN_SPLITS: usize = 32;

/// timed events per decode layer on GPU0 (DSX_EVPROF)
const EV_N: usize = 16;

/// Decode state at a prompt boundary: enough to rewind there. Compressed KV and index-key caches are append-only,
/// so their row counters suffice; the window rings and the compressor's half groups are copied.
pub struct Snapshot {
    pub pos: usize,
    rings: Buf,
    states: Buf,
    counters: Vec<(usize, usize)>,
    engram_len: usize,
}

/// Per-layer geometry of the persistent KV state, taken from the runtime `Config` (no checkpoint-specific constants):
/// the window-ring bytes of every layer, the compressor carry bytes of the layers that own compressed state, and the
/// row widths of the compressed / index-key caches.
#[derive(Debug, Clone)]
pub struct StateGeometry {
    /// per layer: window ring, bf16 [window][head_dim]
    pub ring_bytes: usize,
    /// window rings: one per layer, then the loop adapter's per-pass rings (`--loop`)
    pub n_rings: usize,
    /// per layer: 0, or the compressor's kv + score carry groups (any ratio > 1)
    pub state_bytes: Vec<usize>,
    /// per layer: 0, or one compressed-cache row (bf16 [head_dim]) for the KV source layers
    pub comp_row_bytes: Vec<usize>,
    /// per layer: 0, or one index-key row (bf16 [idx_dim]) for the index-key owners
    pub idx_row_bytes: Vec<usize>,
}

impl StateGeometry {
    pub fn layers(&self) -> usize {
        self.state_bytes.len()
    }

    /// Bytes of a lightweight rewind state (window rings + compressor carry of every layer).
    pub fn rewind_bytes(&self) -> usize {
        self.ring_bytes * self.n_rings + self.state_bytes.iter().sum::<usize>()
    }

    pub fn state_total(&self) -> usize {
        self.state_bytes.iter().sum()
    }
}

/// A lightweight rewind point held in the host arena: every layer's window ring and compressor carry, the row
/// counters and the Engram history length. Compressed KV / index rows stay append-only on the device, so the counters
/// describe them. Prompt checkpoints and prefix anchors share this layout; only prompt checkpoints carry logits, and
/// those live in the session entry (not here).
pub struct HostRewindState {
    pub pos: usize,
    pub counters: Vec<(usize, usize)>,
    pub engram_len: usize,
    rings: Extent,
    states: Option<Extent>,
    payload_bytes: usize,
}

impl HostRewindState {
    /// Arena bytes held by this rewind state (aligned extents).
    pub fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }

    /// Return the extents to the arena (branch invalidation, checkpoint trimming, session eviction).
    pub fn free(&self, arena: &mut HostCacheArena) {
        arena.free(self.rings);
        if let Some(s) = self.states {
            arena.free(s);
        }
    }
}

/// A complete backing state of an independent conversation lineage, parked in the host arena.
///
/// Persistent sequence state (copied): `pos`, every layer's window ring, the used compressed-cache rows, the used
/// index-key rows, the compressor carry/state, `n_comp`, `n_idx`, the full Engram token history and the raw
/// next-token logits of the live state.
///
/// Not persistent, audited before this type was added:
///
/// * `seq_base` — a monotonic handoff sequence number for the CPU/aux worker protocol. It is never rewound on a
///   session switch (the worker only needs it to advance).
/// * adaptive expert state — expert residency, replacement state, decayed usage/hotness, adapt flags and placement.
///   These follow the machine and the current token stream, not a conversation.
/// * transient buffers, rebuilt by the next request: `images` / `img_rows`, `dpost`, `post_attn_done`,
///   `post_ffn_done`, `verify_t` / `vpass` / `vsnap` / `vrows`, scratch buffers, CUDA events and the candidate /
///   top-k / prefill scratch.
///
/// Only rows actually used (`n_comp`, `n_idx`) are copied: a `max_ctx`-sized cache of another session never rides
/// along.
pub struct ParkedState {
    pub pos: usize,
    pub counters: Vec<(usize, usize)>,
    pub engram: Vec<i64>,
    /// raw model logits after the parked sequence (hesitation penalties are applied to a sampling copy only)
    pub logits: Vec<f32>,
    rings: Extent,
    states: Option<Extent>,
    /// per layer: used compressed-cache rows (None when the layer owns no compressed cache)
    comp: Vec<Option<Extent>>,
    /// per layer: used index-key rows (None when the layer owns no index cache)
    idx: Vec<Option<Extent>>,
    payload_bytes: usize,
}

impl ParkedState {
    pub fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }

    /// Return every extent to the arena.
    pub fn free(&self, arena: &mut HostCacheArena) {
        arena.free(self.rings);
        if let Some(s) = self.states {
            arena.free(s);
        }
        for e in self.comp.iter().chain(self.idx.iter()).flatten() {
            arena.free(*e);
        }
    }
}

fn align_up(n: usize, align: usize) -> usize {
    n.div_ceil(align) * align
}

impl GpuModel<'_> {
    fn ring_bytes(&self) -> usize {
        self.m.cfg.window * self.m.cfg.head_dim * 2
    }

    /// Cumulative compressor-state offsets per layer (`layers + 1` entries). Ratios differ per layer, so a single
    /// per-layer size would truncate or overrun the carry buffers of a model that is not ratio-2 everywhere.
    fn state_offsets(&self) -> Vec<usize> {
        let hd = self.m.cfg.head_dim;
        let mut offs = Vec::with_capacity(self.layers.len() + 1);
        offs.push(0);
        for (i, l) in self.layers.iter().enumerate() {
            let ratio = self.m.layers[i].ratio.max(1);
            let bytes = if l.comp_state.is_some() { 2 * ratio * hd * 4 } else { 0 };
            offs.push(offs[i] + bytes);
        }
        offs
    }

    fn state_bytes(&self) -> usize {
        self.state_offsets().last().copied().unwrap_or(0)
    }

    /// Persistent-state geometry of this model instance.
    pub fn state_geometry(&self) -> StateGeometry {
        let c = &self.m.cfg;
        let mut state_bytes = Vec::with_capacity(self.layers.len());
        let mut comp_row_bytes = Vec::with_capacity(self.layers.len());
        let mut idx_row_bytes = Vec::with_capacity(self.layers.len());
        for (i, l) in self.layers.iter().enumerate() {
            let ratio = self.m.layers[i].ratio.max(1);
            state_bytes.push(if l.comp_state.is_some() { 2 * ratio * c.head_dim * 4 } else { 0 });
            comp_row_bytes.push(if l.comp_cache.is_some() { c.head_dim * 2 } else { 0 });
            idx_row_bytes.push(if l.idx_cache.is_some() { c.idx_dim * 2 } else { 0 });
        }
        StateGeometry { ring_bytes: self.ring_bytes(), n_rings: self.layers.len() + self.loop_rings().len(), state_bytes, comp_row_bytes, idx_row_bytes }
    }

    /// Bytes a parked copy of the current sequence needs right now (used rows only, extents aligned).
    pub fn parked_state_bytes(&self) -> usize {
        let geo = self.state_geometry();
        let mut bytes = align_up(geo.ring_bytes * geo.n_rings, crate::hostcache::EXTENT_ALIGN);
        if geo.state_total() > 0 {
            bytes += align_up(geo.state_total(), crate::hostcache::EXTENT_ALIGN);
        }
        for (i, l) in self.layers.iter().enumerate() {
            if geo.comp_row_bytes[i] > 0 && l.n_comp > 0 {
                bytes += align_up(l.n_comp * geo.comp_row_bytes[i], crate::hostcache::EXTENT_ALIGN);
            }
            if geo.idx_row_bytes[i] > 0 && l.n_idx > 0 {
                bytes += align_up(l.n_idx * geo.idx_row_bytes[i], crate::hostcache::EXTENT_ALIGN);
            }
        }
        bytes
    }

    /// Heap bytes a parked copy keeps outside the arena: the full Engram history and the raw next-token logits.
    pub fn parked_heap_bytes(&self) -> usize {
        self.engram_hist.len() * std::mem::size_of::<i64>() + self.m.cfg.vocab * std::mem::size_of::<f32>()
    }

    /// Bytes of a lightweight rewind state (the same layout for prompt checkpoints and prefix anchors).
    pub fn rewind_state_bytes(&self) -> usize {
        let geo = self.state_geometry();
        let mut bytes = align_up(geo.ring_bytes * geo.n_rings, crate::hostcache::EXTENT_ALIGN);
        if geo.state_total() > 0 {
            bytes += align_up(geo.state_total(), crate::hostcache::EXTENT_ALIGN);
        }
        bytes
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    pub fn snapshot(&self) -> Result<Snapshot> {
        let rb = self.ring_bytes();
        let offs = self.state_offsets();
        let nl = self.layers.len();
        let rings = self.g.alloc(rb * (nl + self.loop_rings().len()))?;
        let states = self.g.alloc(self.state_bytes())?;
        for (i, l) in self.layers.iter().enumerate() {
            self.g.dtod(rings.ptr + (i * rb) as u64, l.window.ptr, rb)?;
            if let Some((k, s)) = &l.comp_state {
                let ratio = self.m.layers[i].ratio.max(1);
                let per = ratio * self.m.cfg.head_dim * 4;
                self.g.dtod(states.ptr + offs[i] as u64, k.ptr, per)?;
                self.g.dtod(states.ptr + (offs[i] + per) as u64, s.ptr, per)?;
            }
        }
        for (j, r) in self.loop_rings().iter().enumerate() {
            self.g.dtod(rings.ptr + ((nl + j) * rb) as u64, r.ptr, rb)?;
        }
        self.g.sync()?;
        Ok(Snapshot { pos: self.pos, rings, states, counters: self.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect(), engram_len: self.engram_hist.len() })
    }

    /// The logits left by the last decode `step`: next-token logits after the cached generated tail. Prefill writes its
    /// boundary logits into `PrefillBufs`, so callers must use a saved prompt-boundary checkpoint for that case.
    pub fn read_logits(&self) -> Result<Vec<f32>> {
        self.g.download::<f32>(self.logits.ptr, self.m.cfg.vocab)
    }

    pub fn restore(&mut self, s: &Snapshot) -> Result<()> {
        let rb = self.ring_bytes();
        let offs = self.state_offsets();
        for (i, l) in self.layers.iter_mut().enumerate() {
            self.g.dtod(l.window.ptr, s.rings.ptr + (i * rb) as u64, rb)?;
            if let Some((k, st)) = &l.comp_state {
                let ratio = self.m.layers[i].ratio.max(1);
                let per = ratio * self.m.cfg.head_dim * 4;
                self.g.dtod(k.ptr, s.states.ptr + offs[i] as u64, per)?;
                self.g.dtod(st.ptr, s.states.ptr + (offs[i] + per) as u64, per)?;
            }
            (l.n_comp, l.n_idx) = s.counters[i];
        }
        let nl = self.layers.len();
        for (j, r) in self.loop_rings().iter().enumerate() {
            self.g.dtod(r.ptr, s.rings.ptr + ((nl + j) * rb) as u64, rb)?;
        }
        self.engram_hist.truncate(s.engram_len);
        self.pos = s.pos;
        self.topk_k = 0;
        self.g.sync()
    }

    /// Copy the decode state into `s` (buffers reused): verify_spec's rewind point.
    fn snapshot_into(&self, s: &mut Snapshot) -> Result<()> {
        let rb = self.ring_bytes();
        let offs = self.state_offsets();
        for (i, l) in self.layers.iter().enumerate() {
            self.g.dtod(s.rings.ptr + (i * rb) as u64, l.window.ptr, rb)?;
            if let Some((k, st)) = &l.comp_state {
                let ratio = self.m.layers[i].ratio.max(1);
                let per = ratio * self.m.cfg.head_dim * 4;
                self.g.dtod(s.states.ptr + offs[i] as u64, k.ptr, per)?;
                self.g.dtod(s.states.ptr + (offs[i] + per) as u64, st.ptr, per)?;
            }
        }
        let nl = self.layers.len();
        for (j, r) in self.loop_rings().iter().enumerate() {
            self.g.dtod(s.rings.ptr + ((nl + j) * rb) as u64, r.ptr, rb)?;
        }
        s.counters = self.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect();
        s.engram_len = self.engram_hist.len();
        s.pos = self.pos;
        Ok(())
    }

    /// Capture a lightweight rewind point into the host arena. All copies are enqueued on the engine stream and the
    /// stream is synchronized once before returning, so the arena bytes are safe to read/reuse afterwards (the
    /// park/restore boundary groups copies; there is no per-row or per-layer synchronization).
    pub fn capture_rewind(&self, arena: &mut HostCacheArena) -> Result<HostRewindState> {
        let geo = self.state_geometry();
        let ring_total = geo.ring_bytes * geo.n_rings;
        let state_total = geo.state_total();
        let rings = arena.allocate(ring_total).map_err(|e| anyhow::anyhow!("{e}"))?;
        let states = if state_total > 0 {
            match arena.allocate(state_total) {
                Ok(e) => Some(e),
                Err(e) => {
                    arena.free(rings);
                    return Err(anyhow::anyhow!("{e}"));
                }
            }
        } else {
            None
        };
        let offs = self.state_offsets();
        let ring_ptr = arena.extent_ptr(rings);
        let state_ptr = states.map(|s| arena.extent_ptr(s));
        let copy = (|| -> Result<()> {
            for (i, l) in self.layers.iter().enumerate() {
                self.g.dtoh_ptr(unsafe { ring_ptr.add(i * geo.ring_bytes) }, l.window.ptr, geo.ring_bytes)?;
                if let (Some((k, s)), Some(base)) = (&l.comp_state, state_ptr) {
                    let ratio = self.m.layers[i].ratio.max(1);
                    let per = ratio * self.m.cfg.head_dim * 4;
                    unsafe {
                        self.g.dtoh_ptr(base.add(offs[i]), k.ptr, per)?;
                        self.g.dtoh_ptr(base.add(offs[i] + per), s.ptr, per)?;
                    }
                }
            }
            for (j, r) in self.loop_rings().iter().enumerate() {
                self.g.dtoh_ptr(unsafe { ring_ptr.add((self.layers.len() + j) * geo.ring_bytes) }, r.ptr, geo.ring_bytes)?;
            }
            self.g.sync()
        })();
        if let Err(e) = copy {
            arena.free(rings);
            if let Some(s) = states {
                arena.free(s);
            }
            return Err(e);
        }
        let mut bytes = rings.len();
        if let Some(s) = states {
            bytes += s.len();
        }
        Ok(HostRewindState {
            pos: self.pos,
            counters: self.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect(),
            engram_len: self.engram_hist.len(),
            rings,
            states,
            payload_bytes: bytes,
        })
    }

    /// Rewind to a host-backed checkpoint/anchor: restore window rings and compressor carry, reset the row counters
    /// and truncate the Engram history. Compressed and index rows below the counters stay as they are (append-only),
    /// and rows above them are rewritten by the replay that follows.
    pub fn restore_rewind(&mut self, arena: &HostCacheArena, s: &HostRewindState) -> Result<()> {
        let geo = self.state_geometry();
        let offs = self.state_offsets();
        let ring_ptr = arena.extent_ptr(s.rings) as *const u8;
        let state_ptr = s.states.map(|e| arena.extent_ptr(e) as *const u8);
        for (i, l) in self.layers.iter_mut().enumerate() {
            self.g.htod_ptr(l.window.ptr, unsafe { ring_ptr.add(i * geo.ring_bytes) }, geo.ring_bytes)?;
            if let (Some((k, st)), Some(base)) = (&l.comp_state, state_ptr) {
                let ratio = self.m.layers[i].ratio.max(1);
                let per = ratio * self.m.cfg.head_dim * 4;
                unsafe {
                    self.g.htod_ptr(k.ptr, base.add(offs[i]), per)?;
                    self.g.htod_ptr(st.ptr, base.add(offs[i] + per), per)?;
                }
            }
            (l.n_comp, l.n_idx) = s.counters[i];
        }
        let nl = self.layers.len();
        for (j, r) in self.loop_rings().iter().enumerate() {
            self.g.htod_ptr(r.ptr, unsafe { ring_ptr.add((nl + j) * geo.ring_bytes) }, geo.ring_bytes)?;
        }
        self.engram_hist.truncate(s.engram_len);
        self.pos = s.pos;
        self.topk_k = 0;
        self.g.sync()
    }

    /// Park the full backing state of the current sequence into the host arena (used rows only) together with the raw
    /// next-token logits and the full Engram history. One synchronization covers every copy.
    ///
    /// `logits` is supplied by the caller instead of being read from the device: prefill writes its boundary logits
    /// into `PrefillBufs`, so a request that ends before its first `step` would otherwise park stale decode logits.
    pub fn park_state(&self, arena: &mut HostCacheArena, logits: Vec<f32>) -> Result<ParkedState> {
        let geo = self.state_geometry();
        let layers = geo.layers();
        let ring_total = geo.ring_bytes * geo.n_rings;
        let state_total = geo.state_total();
        let mut bytes = 0usize;
        let cleanup = |arena: &mut HostCacheArena, rings: Extent, states: Option<Extent>, comp: Vec<Option<Extent>>, idx: Vec<Option<Extent>>| {
            arena.free(rings);
            if let Some(s) = states {
                arena.free(s);
            }
            for e in comp.iter().chain(idx.iter()).flatten() {
                arena.free(*e);
            }
        };
        let rings = match arena.allocate(ring_total) {
            Ok(e) => e,
            Err(e) => return Err(anyhow::anyhow!("{e}")),
        };
        bytes += rings.len();
        let states = if state_total > 0 {
            match arena.allocate(state_total) {
                Ok(e) => {
                    bytes += e.len();
                    Some(e)
                }
                Err(e) => {
                    cleanup(arena, rings, None, vec![], vec![]);
                    return Err(anyhow::anyhow!("{e}"));
                }
            }
        } else {
            None
        };
        let mut comp: Vec<Option<Extent>> = Vec::with_capacity(layers);
        let mut idx: Vec<Option<Extent>> = Vec::with_capacity(layers);
        for (i, l) in self.layers.iter().enumerate() {
            let comp_row = geo.comp_row_bytes[i];
            let idx_row = geo.idx_row_bytes[i];
            let c = if comp_row > 0 && l.n_comp > 0 {
                match arena.allocate(l.n_comp * comp_row) {
                    Ok(e) => {
                        bytes += e.len();
                        Some(e)
                    }
                    Err(e) => {
                        cleanup(arena, rings, states, comp, idx);
                        return Err(anyhow::anyhow!("{e}"));
                    }
                }
            } else {
                None
            };
            let x = if idx_row > 0 && l.n_idx > 0 {
                match arena.allocate(l.n_idx * idx_row) {
                    Ok(e) => {
                        bytes += e.len();
                        Some(e)
                    }
                    Err(e) => {
                        comp.push(c);
                        cleanup(arena, rings, states, comp, idx);
                        return Err(anyhow::anyhow!("{e}"));
                    }
                }
            } else {
                None
            };
            comp.push(c);
            idx.push(x);
        }
        let offs = self.state_offsets();
        let ring_ptr = arena.extent_ptr(rings);
        let state_ptr = states.map(|e| arena.extent_ptr(e));
        let copied = (|| -> Result<(Vec<f32>, Vec<i64>)> {
            let engram = self.engram_hist.clone();
            for (i, l) in self.layers.iter().enumerate() {
                self.g.dtoh_ptr(unsafe { ring_ptr.add(i * geo.ring_bytes) }, l.window.ptr, geo.ring_bytes)?;
                if let (Some((k, s)), Some(base)) = (&l.comp_state, state_ptr) {
                    let ratio = self.m.layers[i].ratio.max(1);
                    let per = ratio * self.m.cfg.head_dim * 4;
                    unsafe {
                        self.g.dtoh_ptr(base.add(offs[i]), k.ptr, per)?;
                        self.g.dtoh_ptr(base.add(offs[i] + per), s.ptr, per)?;
                    }
                }
                if let Some(e) = comp[i] {
                    self.g.dtoh_ptr(arena.extent_ptr(e), l.comp_cache.as_ref().expect("comp cache").ptr, l.n_comp * geo.comp_row_bytes[i])?;
                }
                if let Some(e) = idx[i] {
                    self.g.dtoh_ptr(arena.extent_ptr(e), l.idx_cache.as_ref().expect("index cache").ptr, l.n_idx * geo.idx_row_bytes[i])?;
                }
            }
            for (j, r) in self.loop_rings().iter().enumerate() {
                self.g.dtoh_ptr(unsafe { ring_ptr.add((self.layers.len() + j) * geo.ring_bytes) }, r.ptr, geo.ring_bytes)?;
            }
            self.g.sync()?;
            Ok((logits, engram))
        })();
        let (logits, engram) = match copied {
            Ok(v) => v,
            Err(e) => {
                cleanup(arena, rings, states, comp, idx);
                return Err(e);
            }
        };
        Ok(ParkedState {
            pos: self.pos,
            counters: self.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect(),
            engram,
            logits,
            rings,
            states,
            comp,
            idx,
            payload_bytes: bytes,
        })
    }

    /// Restore a parked backing state: window rings, compressor carry, every used compressed/index row, the counters,
    /// the full Engram history, the position and the raw logits come back; the next prefill or decode continues from
    /// exactly where the session was parked.
    pub fn restore_state(&mut self, arena: &HostCacheArena, s: &ParkedState) -> Result<()> {
        let geo = self.state_geometry();
        let offs = self.state_offsets();
        anyhow::ensure!(s.counters.len() == self.layers.len(), "parked state has {} layers, model has {}", s.counters.len(), self.layers.len());
        let ring_ptr = arena.extent_ptr(s.rings) as *const u8;
        let state_ptr = s.states.map(|e| arena.extent_ptr(e) as *const u8);
        for (i, l) in self.layers.iter_mut().enumerate() {
            self.g.htod_ptr(l.window.ptr, unsafe { ring_ptr.add(i * geo.ring_bytes) }, geo.ring_bytes)?;
            if let (Some((k, st)), Some(base)) = (&l.comp_state, state_ptr) {
                let ratio = self.m.layers[i].ratio.max(1);
                let per = ratio * self.m.cfg.head_dim * 4;
                unsafe {
                    self.g.htod_ptr(k.ptr, base.add(offs[i]), per)?;
                    self.g.htod_ptr(st.ptr, base.add(offs[i] + per), per)?;
                }
            }
            let (n_comp, n_idx) = s.counters[i];
            if let (Some(e), Some(cache)) = (s.comp[i], l.comp_cache.as_ref()) {
                let len = n_comp * geo.comp_row_bytes[i];
                anyhow::ensure!(len <= e.len() && len <= cache.bytes, "parked compressed rows exceed the cache");
                self.g.htod_ptr(cache.ptr, arena.extent_ptr(e) as *const u8, len)?;
            }
            if let (Some(e), Some(cache)) = (s.idx[i], l.idx_cache.as_ref()) {
                let len = n_idx * geo.idx_row_bytes[i];
                anyhow::ensure!(len <= e.len() && len <= cache.bytes, "parked index rows exceed the cache");
                self.g.htod_ptr(cache.ptr, arena.extent_ptr(e) as *const u8, len)?;
            }
            l.n_comp = n_comp;
            l.n_idx = n_idx;
        }
        let nl = self.layers.len();
        for (j, r) in self.loop_rings().iter().enumerate() {
            self.g.htod_ptr(r.ptr, unsafe { ring_ptr.add((nl + j) * geo.ring_bytes) }, geo.ring_bytes)?;
        }
        self.engram_hist.clear();
        self.engram_hist.extend_from_slice(&s.engram);
        self.pos = s.pos;
        self.topk_k = 0;
        self.g.sync()
    }

    /// Speculative verify: like `verify` (logits after each of up to 8 tokens), but rewindable: `keep(k)` afterwards
    /// keeps the first k tokens' effects and drops the rest without another forward pass.
    pub fn verify_spec(&mut self, pb: &PrefillBufs, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let c = &self.m.cfg;
        if self.vsnap.is_none() {
            let (rb, sb) = (self.ring_bytes(), self.state_bytes());
            let n = self.layers.len();
            self.vsnap = Some(Snapshot { pos: 0, rings: self.g.alloc(rb * n)?, states: self.g.alloc(sb * n)?, counters: vec![], engram_len: 0 });
            self.vrows = Some(self.g.alloc(n * 2 * crate::handoff::MAXT * c.head_dim * 4)?);
        }
        let mut snap = self.vsnap.take().unwrap();
        self.snapshot_into(&mut snap)?;
        self.vsnap = Some(snap);
        let p0 = self.pos;
        let r = self.verify(pb, tokens)?;
        self.vpass = Some((p0, tokens.len(), self.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect()));
        Ok(r)
    }

    /// After verify_spec: keep the first `k` (1..=T) verified tokens. Rejected positions get their window slots back;
    /// compressed / index rows and the ratio-2 carry are recounted for the kept prefix.
    pub fn keep(&mut self, k: usize) -> Result<()> {
        let (p0, t, after) = self.vpass.take().expect("keep without verify_spec");
        anyhow::ensure!(k >= 1 && k <= t, "keep {k} of {t}");
        if k == t {
            return Ok(());
        }
        let c = &self.m.cfg;
        let (w, hd) = (c.window, c.head_dim);
        let snap = self.vsnap.as_ref().unwrap();
        let rows = self.vrows.as_ref().unwrap().ptr;
        let (rb, slot) = (self.ring_bytes(), hd * 2);
        // positions in [p0, p0 + k) that end a group of `ratio` (the compressed rows they add)
        let ends = |ratio: usize, n: usize| (p0..p0 + n).filter(|p| (p + 1) % ratio == 0).count();
        for (i, l) in self.layers.iter_mut().enumerate() {
            for p in p0 + k..p0 + t {
                let o = ((p % w) * slot) as u64;
                self.g.dtod(l.window.ptr + o, snap.rings.ptr + (i * rb) as u64 + o, slot)?;
            }
            let ratio = self.m.layers[i].ratio.max(1);
            let (b, a) = (snap.counters[i], after[i]);
            if a.0 > b.0 {
                l.n_comp = b.0 + ends(ratio, k);
            }
            if a.1 > b.1 {
                l.n_idx = b.1 + ends(ratio, k);
            }
            // ratio 2: the kept prefix ending on an even position leaves that position waiting in the carry
            if let Some((ks, ss)) = &l.comp_state {
                if ratio == 2 && a.0 > b.0 && (p0 + k - 1) % 2 == 0 {
                    let base = rows + (i * 2 * crate::handoff::MAXT * hd * 4) as u64;
                    let r = ((k - 1) * hd * 4) as u64;
                    self.g.dtod(ks.ptr, base + r, hd * 4)?;
                    self.g.dtod(ss.ptr, base + (crate::handoff::MAXT * hd * 4) as u64 + r, hd * 4)?;
                }
            }
        }
        self.engram_hist.truncate(snap.engram_len + k);
        self.pos = p0 + k;
        Ok(())
    }

    /// Forget the sequence (caches are overwritten as positions are refilled; stale window slots are masked).
    pub fn reset(&mut self) {
        for l in self.layers.iter_mut() {
            l.n_comp = 0;
            l.n_idx = 0;
        }
        self.engram_hist.clear();
        self.pos = 0;
        self.topk_k = 0;
    }

    /// Logits after every token of `tokens` (one pass, decoder on every row): quality evaluation.
    pub fn eval_logits(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let pb = self.pb.take().expect("prefill buffers");
        anyhow::ensure!(tokens.len() <= pb.tmax, "eval sequence longer than the prefill chunk");
        let r = self.prefill_pass(&pb, tokens, true, true);
        self.pb = Some(pb);
        Ok(r?.unwrap())
    }

    /// Prefill `tokens` (continuing at self.pos) in chunks of at most `pb.tmax`; returns the last token's logits.
    /// Earlier chunks skip the decoder half, so the final chunk must cover the decoder cone (19 windows) unless the
    /// whole call fits in one chunk.
    pub fn prefill(&mut self, pb: &PrefillBufs, tokens: &[u32]) -> Result<Vec<f32>> {
        let cone = self.cone();
        let total = tokens.len();
        let mut s0 = 0;
        let mut logits = None;
        while s0 < total {
            let mut e = (s0 + pb.tmax).min(total);
            if e < total && total - e < cone {
                e = total.saturating_sub(cone).max(s0 + 1);
            }
            logits = self.prefill_chunk(pb, &tokens[s0..e], e == total)?;
            s0 = e;
        }
        logits.ok_or_else(|| anyhow::anyhow!("empty prompt"))
    }
}

/// The model's expert bytes for the tiering thread: from the arena when it holds them (read under its lock, so an
/// arena move on the engine thread waits), else the mapped file.
struct ModelExperts(&'static Model, Option<&'static crate::experts::Arena>);

impl crate::tier::ExpertBytes for ModelExperts {
    fn parts(&self, l: usize, e: usize) -> [&[u8]; 3] {
        let x = &self.0.layers[l].experts[e];
        [x.gate.bytes(), x.up.bytes(), x.down.bytes()]
    }

    fn read(&self, l: usize, e: usize, f: &mut dyn FnMut([&[u8]; 3])) {
        if !self.1.is_some_and(|a| a.read_locked(l, e, f)) {
            f(self.parts(l, e))
        }
    }
}
