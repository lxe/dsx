//! The loop adapter (`crate::looped`, `--loop DIR`) on the GPU runner: its weights uploaded once, the window rings of
//! passes 1.., the anchor (the four streams leaving the layer before the core) and the kernel launches of the
//! workspace entry, LoopCD and the rank-16 LoRA. `GpuModel` walks `visits` (layer, pass) instead of the layers; with
//! no loop the visits are the layers in order and none of this exists.

use super::GpuModel;
use crate::gpu::{Arg, Buf, Gpu};
use crate::looped::{Lora, Loop};
use crate::model::Config;
use anyhow::{Result, ensure};
use std::collections::HashMap;

/// One uploaded LoRA site: A f32 [groups][inp][16], B f32 [groups][16][out].
#[derive(Clone, Copy)]
pub(crate) struct Site {
    a: u64,
    b: u64,
    pub inp: usize,
    pub out: usize,
    pub groups: usize,
}

/// The eight sites of one adapted layer, as device pointers (Copy: no borrow of the model while it runs).
#[derive(Clone, Copy)]
pub(crate) struct LoraPtrs {
    pub wq_a: Site,
    pub wkv: Site,
    pub wq_b: Site,
    pub wo_a: Site,
    pub wo_b: Site,
    pub w1: Site,
    pub w3: Site,
    pub w2: Site,
    pub scale: f32,
}

/// scratch slots for the LoRA down-projections (sites that can run at once, e.g. wkv on the par stream beside wq_b)
pub(crate) const Z_WQA: usize = 0;
pub(crate) const Z_WKV: usize = 1;
pub(crate) const Z_WQB: usize = 2;
pub(crate) const Z_WOA: usize = 3;
pub(crate) const Z_WOB: usize = 4;
pub(crate) const Z_W1: usize = 5;
pub(crate) const Z_W3: usize = 6;
pub(crate) const Z_W2: usize = 7;

pub(crate) struct GpuLoop {
    pub lp: &'static Loop,
    /// (layer, pass) of every visit of one token
    pub visits: Vec<(usize, usize)>,
    core: HashMap<usize, LoraPtrs>,
    coda: HashMap<usize, LoraPtrs>,
    /// per pass slot 1..: (gs, gm, a, b) device pointers and the rank
    entries: Vec<([u64; 4], usize)>,
    /// window rings of passes 1.., [(pass - 1) * core layers + layer - core start], bf16 [W][hd] like a layer's
    pub rings: Vec<Buf>,
    /// rows the per-row buffers hold (1 for decode; prefill's loop rows)
    pub rows: usize,
    /// prefill: rows kept at the anchor and at the last entry (LoopCD's reference), the chunk's last rows
    pub na: usize,
    pub np: usize,
    anchor: Buf,
    anchor_mix: Buf,
    prev: Option<Buf>,
    z: Buf,
    ez: Buf,
    st: Buf,
    _w: Vec<Buf>,
}

impl GpuLoop {
    /// `rows`: the most rows one prefill pass runs through a looped layer (1 without prefill buffers).
    pub fn new(g: &Gpu, lp: &'static Loop, c: &Config, rows: usize) -> Result<GpuLoop> {
        ensure!(lp.passes >= 2, "a loop of {} pass(es) is the stock model", lp.passes);
        ensure!(lp.core.0 > c.cand_layer && lp.core.1 <= c.n_layers, "loop core {:?}: must sit after the candidate layer {}", lp.core, c.cand_layer);
        ensure!(c.index_sources.contains(&lp.core.0), "loop core starts at layer {}, which is not an index source (its top-k would carry over between passes)", lp.core.0);
        ensure!((lp.core.0..c.n_layers).all(|l| !c.kv_sources.contains(&l) && !c.engram_layers.contains(&l)), "layers from {} on own compressed state or Engram: a loop there is not supported", lp.core.0);
        let rows = rows.max(1);
        let mut w = vec![];
        let mut up = |v: &[f32]| -> Result<u64> {
            let b = g.upload(v)?;
            let p = b.ptr;
            w.push(b);
            Ok(p)
        };
        let mut site = |ls: &[&Lora]| -> Result<Site> {
            let l0 = ls[0];
            ensure!(l0.r == 16 && ls.iter().all(|l| l.r == 16 && l.inp == l0.inp && l.out == l0.out), "LoRA rank {} (the kernels take 16)", l0.r);
            let a: Vec<f32> = ls.iter().flat_map(|l| l.a.iter().copied()).collect();
            let b: Vec<f32> = ls.iter().flat_map(|l| l.b.iter().copied()).collect();
            Ok(Site { a: up(&a)?, b: up(&b)?, inp: l0.inp, out: l0.out, groups: ls.len() })
        };
        let mut layer = |l: &crate::looped::LayerLora| -> Result<LoraPtrs> {
            ensure!(l.wo_a.len() == c.o_groups, "wo_a LoRA: {} groups", l.wo_a.len());
            Ok(LoraPtrs {
                wq_a: site(&[&l.wq_a])?,
                wkv: site(&[&l.wkv])?,
                wq_b: site(&[&l.wq_b])?,
                wo_a: site(&l.wo_a.iter().collect::<Vec<_>>())?,
                wo_b: site(&[&l.wo_b])?,
                w1: site(&[&l.w1])?,
                w3: site(&[&l.w3])?,
                w2: site(&[&l.w2])?,
                scale: l.scale,
            })
        };
        let mut core = HashMap::new();
        for (&li, l) in &lp.core_lora {
            core.insert(li, layer(l)?);
        }
        let mut coda = HashMap::new();
        for (&li, l) in &lp.coda_lora {
            coda.insert(li, layer(l)?);
        }
        let mut entries = vec![];
        let mut rank = 0;
        for e in &lp.entries {
            ensure!(e.gs.len() == c.hc * c.dim && e.a.len() == 2 * c.dim * e.rank && e.rank % 8 == 0, "entry shapes");
            rank = rank.max(e.rank);
            entries.push(([up(&e.gs)?, up(&e.gm)?, up(&e.a)?, up(&e.b)?], e.rank));
        }
        let ncore = lp.core.1 - lp.core.0;
        let ring = c.window * c.head_dim * 2;
        let rings = (0..(lp.passes - 1) * ncore).map(|_| g.alloc_zeroed(ring)).collect::<Result<Vec<_>>>()?;
        let hrow = c.hc * c.dim;
        let gl = GpuLoop {
            lp,
            visits: Loop::visits(Some(lp), c.n_layers),
            core,
            coda,
            entries,
            rings,
            rows,
            na: 0,
            np: 0,
            anchor: g.alloc(rows * hrow * 2)?,
            anchor_mix: g.alloc(rows * 24 * 4)?,
            prev: if lp.cd_omega != 0.0 { Some(g.alloc(rows * hrow * 2)?) } else { None },
            z: g.alloc(8 * rows * c.o_groups.max(1) * 16 * 4)?,
            ez: g.alloc(rows * c.hc * rank.max(8) * 4)?,
            st: g.alloc(rows * c.hc * 4 * 4)?,
            _w: w,
        };
        let mb = |b: usize| b as f64 / 1e6;
        let wbytes: usize = gl._w.iter().map(|b| b.bytes).sum();
        eprintln!(
            "loop adapter on the GPU: {} visits per token, {:.0} MB of weights, {:.1} MB of rings, {:.0} MB of row buffers ({} rows)",
            gl.visits.len(),
            mb(wbytes),
            mb(gl.rings.len() * ring),
            mb(gl.anchor.bytes + gl.anchor_mix.bytes + gl.prev.as_ref().map_or(0, |b| b.bytes) + gl.z.bytes + gl.ez.bytes + gl.st.bytes),
            rows
        );
        Ok(gl)
    }

    /// the LoRA of layer `li` on pass `p`, if it has one (a zeroed adapter has none: its layers keep the fused paths)
    pub fn lora(&self, li: usize, p: usize) -> Option<LoraPtrs> {
        self.lp.lora(li, p)?;
        let l = if (self.lp.core.0..self.lp.core.1).contains(&li) { self.core.get(&li) } else { self.coda.get(&li) };
        l.copied().filter(|l| l.scale != 0.0)
    }

    /// index into `rings` of layer `li`'s ring on pass `p` (None: the layer's own ring)
    pub fn ring(&self, li: usize, p: usize) -> Option<usize> {
        (p >= 1 && (self.lp.core.0..self.lp.core.1).contains(&li)).then(|| (p - 1) * (self.lp.core.1 - self.lp.core.0) + li - self.lp.core.0)
    }

    /// the visit after which the anchor is taken (the last layer before the core)
    pub fn anchor_visit(&self) -> usize {
        self.lp.core.0 - 1
    }

    /// pass number if visit `vi` starts a pass >= 1 (enters through the workspace entry)
    pub fn enters(&self, vi: usize) -> Option<usize> {
        let (li, p) = self.visits[vi];
        (li == self.lp.core.0 && p >= 1 && !self.lp.plain).then_some(p)
    }

    /// visit `vi` ends a pass of the core
    pub fn pass_end(&self, vi: usize) -> Option<usize> {
        let (li, p) = self.visits[vi];
        (li + 1 == self.lp.core.1).then_some(p)
    }

    /// the residual after visit `vi` must be complete (no deferred experts carried into the next visit): the anchor and
    /// the end of every pass feed the entry
    pub fn flush(&self, vi: usize) -> bool {
        vi == self.anchor_visit() || self.pass_end(vi).is_some()
    }

    /// the index of the first visit of pass 1 (the loop's prefill rows are sized from it)
    pub fn first_entry_visit(&self) -> usize {
        self.visits.iter().position(|&v| v == (self.lp.core.0, 1)).expect("a pass 1")
    }
}

impl GpuModel<'_> {
    fn z_ptr(&self, slot: usize, rows: usize) -> u64 {
        let gl = self.lp.as_ref().unwrap();
        debug_assert!(rows <= gl.rows);
        gl.z.ptr + (slot * gl.rows * self.m.cfg.o_groups.max(1) * 16 * 4) as u64
    }

    /// z = x A for `rows` rows (row stride `ldx` elements; f16 when `xf16`) into scratch `slot`
    pub(crate) fn lora_down(&self, s: &Site, x: u64, ldx: usize, xf16: bool, rows: usize, slot: usize) -> Result<()> {
        self.g.launch(self.k["lora_down"], (rows as u32, s.groups as u32, 1), 256, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::I(xf16 as i32), Arg::P(s.a), Arg::I(s.inp as i32), Arg::P(self.z_ptr(slot, rows))])
    }

    /// y += bf16(scale z B) for `rows` rows (row stride `ldy`)
    pub(crate) fn lora_up(&self, s: &Site, y: u64, ldy: usize, rows: usize, slot: usize, scale: f32) -> Result<()> {
        self.g.launch(self.k["lora_up"], ((s.out as u32).div_ceil(256), (rows * s.groups) as u32, 1), 256, 0, &[Arg::P(self.z_ptr(slot, rows)), Arg::P(s.b), Arg::I(s.out as i32), Arg::P(y), Arg::I(ldy as i32), Arg::I(s.groups as i32), Arg::F(scale)])
    }

    /// y[rows][out] += LoRA(x[rows][inp]) (dense rows: ldx = inp, ldy = out unless given)
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lora_add(&self, s: &Site, x: u64, ldx: usize, xf16: bool, y: u64, ldy: usize, rows: usize, slot: usize, scale: f32) -> Result<()> {
        self.lora_down(s, x, ldx, xf16, rows, slot)?;
        self.lora_up(s, y, ldy, rows, slot, scale)
    }

    /// keep the residual `h` and the mixes `mix` of `rows` rows (the anchor; prefill: the last `rows` rows)
    pub(crate) fn loop_anchor(&self, h: u64, mix: u64, rows: usize) -> Result<()> {
        let gl = self.lp.as_ref().unwrap();
        ensure!(rows <= gl.rows, "loop: {rows} rows past the anchor buffer's {}", gl.rows);
        let n = rows * self.m.cfg.hc * self.m.cfg.dim;
        self.g.launch(self.k["to_bf16"], ((n as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(h), Arg::P(gl.anchor.ptr), Arg::I(n as i32)])?;
        self.g.dtod(gl.anchor_mix.ptr, mix, rows * 24 * 4)
    }

    /// the workspace entry of pass `p` on `rows` rows of `h` (the previous pass's output), from anchor rows
    /// `aoff..aoff + rows`; their mixes go back to the anchor's. Keeps the previous pass for LoopCD first.
    pub(crate) fn loop_enter(&self, p: usize, h: u64, mix: u64, rows: usize, aoff: usize) -> Result<()> {
        let gl = self.lp.as_ref().unwrap();
        let c = &self.m.cfg;
        let (d, hc) = (c.dim, c.hc);
        let n = rows * hc * d;
        if let (Some(prev), true) = (gl.prev.as_ref(), p + 1 == gl.lp.passes) {
            self.g.launch(self.k["to_bf16"], ((n as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(h), Arg::P(prev.ptr), Arg::I(n as i32)])?;
        }
        let slot = p.min(gl.lp.trained_passes - 1) - 1;
        let ([gs, gm, a, b], r) = gl.entries[slot];
        let anc = gl.anchor.ptr + (aoff * hc * d * 2) as u64;
        self.g.launch(self.k["loop_entry_z"], ((rows * hc) as u32, (r / 8) as u32, 1), 256, 0, &[Arg::P(anc), Arg::P(h), Arg::P(a), Arg::I(d as i32), Arg::I(r as i32), Arg::P(gl.ez.ptr), Arg::P(gl.st.ptr)])?;
        self.g.launch(self.k["loop_entry_out"], ((d as u32).div_ceil(256), (rows * hc) as u32, 1), 256, 0, &[Arg::P(anc), Arg::P(h), Arg::P(gl.ez.ptr), Arg::P(b), Arg::P(gs), Arg::P(gm), Arg::I(d as i32), Arg::I(r as i32), Arg::I(hc as i32), Arg::P(gl.st.ptr)])?;
        self.g.dtod(mix, gl.anchor_mix.ptr + (aoff * 24 * 4) as u64, rows * 24 * 4)
    }

    /// LoopCD on `rows` rows of `h` against the kept previous pass (its rows `poff..`)
    pub(crate) fn loop_cd(&self, h: u64, rows: usize, poff: usize) -> Result<()> {
        let gl = self.lp.as_ref().unwrap();
        let Some(prev) = gl.prev.as_ref() else { return Ok(()) };
        let c = &self.m.cfg;
        let rf = prev.ptr + (poff * c.hc * c.dim * 2) as u64;
        self.g.launch(self.k["loop_cd"], ((rows * c.hc) as u32, 1, 1), 256, 0, &[Arg::P(h), Arg::P(rf), Arg::I(c.dim as i32), Arg::F(gl.lp.cd_omega)])
    }

    /// visits of one token: the layers, or the looped walk
    pub(crate) fn n_visits(&self) -> usize {
        self.lp.as_ref().map_or(self.m.cfg.n_layers, |g| g.visits.len())
    }

    /// (layer, pass) of visit `vi`
    pub(crate) fn visit(&self, vi: usize) -> (usize, usize) {
        self.lp.as_ref().map_or((vi, 0), |g| g.visits[vi])
    }

    /// decoder rows the final prefill chunk must hold: every visit after the candidate layer reaches one window back
    pub fn cone(&self) -> usize {
        let c = &self.m.cfg;
        (self.n_visits() - 1 - c.cand_layer) * c.window
    }

    /// swap layer `li`'s window ring with pass `p`'s (a no-op for pass 0 and layers outside the core); call again after
    /// the layer to swap back
    pub(crate) fn loop_swap_ring(&mut self, li: usize, p: usize) {
        if let Some(i) = self.lp.as_ref().and_then(|g| g.ring(li, p)) {
            let gl = self.lp.as_mut().unwrap();
            std::mem::swap(&mut self.layers[li].window, &mut gl.rings[i]);
        }
    }

    /// the loop's window rings (after the layers' in snapshots and parked states)
    pub(crate) fn loop_rings(&self) -> &[Buf] {
        self.lp.as_ref().map_or(&[], |g| &g.rings)
    }
}
