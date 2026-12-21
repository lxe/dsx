//! Split contiguous groups of 32 heads across a verified peer pair (NVLink unless forced).
//! Only the encoder uses TP. Both GPUs finish O-A before we reuse the auxiliary
//! expert scratch for MoE. The main GPU retains the canonical KV cache.
use super::*;
use crate::gpu::Event;
use std::sync::Once;

const CHUNK: usize = 4096;
const HEADS: usize = 32;
const WIDTH: usize = 512;
const HALF_Q: usize = HEADS * WIDTH;
const Q_BYTES: usize = CHUNK * HALF_Q * 4;
const MAX_ROWS: usize = 262144;
const BYTES: usize = Q_BYTES + MAX_ROWS * WIDTH * 2;
const LAST_ENCODER: usize = 20;

pub(super) struct Attention {
    scratch: Buf,
    kernel: crate::attn::SparseAttnTc,
    pack: Kernel,
    rope: Kernel,
    fp8: Kernel,
    ready: Event,
    done: Event,
    first: Once,
}

fn supported(gm: &GpuModel<'_>, aux: &Gpu) -> bool {
    let c = &gm.m.cfg;
    let shape = (c.dim, c.n_heads, c.head_dim, c.rope_dim, c.q_lora, c.o_groups, c.o_lora);
    let q8 = |mat: &DMat, rows, cols| mat.ty == GType::Q8_0 && mat.q6.is_none() && (mat.rows, mat.cols) == (rows, cols);
    !gm.g.is_pre_sm80()
        && !aux.is_pre_sm80()
        && gm.lp.is_none()
        && gm.pb.as_ref().is_some_and(|pb| pb.tmp.is_none())
        && shape == (5120, 64, WIDTH, 64, 1280, 8, 1024)
        && c.window == 128
        && c.idx_topk == 512
        && c.cand_layer == LAST_ENCODER
        && c.kv_sources.as_slice() == [2, 8, 14, 20]
        && gm.layers.len() > LAST_ENCODER
        && gm.layers[..=LAST_ENCODER].iter().all(|l| !l.q_b.act_fp8 && q8(&l.q_b, 32768, 1280) && q8(&l.o_a, 8192, 4096))
}

fn policy(allowed: bool, chunk: usize, ctx: usize, available: usize, auto_budget: bool) -> Result<()> {
    anyhow::ensure!(allowed, "disabled or no verified NVLink");
    anyhow::ensure!(chunk == CHUNK && ctx <= MAX_ROWS, "unsupported chunk or context");
    anyhow::ensure!(available >= BYTES + if auto_budget { 256 << 20 } else { 0 }, "insufficient auxiliary memory");
    Ok(())
}

impl PeerPlan {
    // Only auto-sized expert stores can give up space. Respect explicit budgets.
    pub(in crate::gpumodel) fn reserve_attention(
        &mut self,
        gm: &GpuModel<'_>,
        aux: &Gpu,
        chunk: usize,
        ctx: usize,
        available: usize,
        auto_budget: bool,
    ) -> usize {
        let link = self.link;
        let init = || -> Result<Attention> {
            let link = link.ok_or_else(|| anyhow::anyhow!("no verified peer path"))?;
            policy(link.allows("DSX_PREFILL_PEER_ATTENTION"), chunk, ctx, available, auto_budget)?;
            anyhow::ensure!(supported(gm, aux), "unsupported model, buffers or GPU");
            aux.bind();
            Ok(Attention {
                scratch: aux.alloc(BYTES)?,
                kernel: crate::attn::SparseAttnTc::new(aux)?,
                pack: aux.kernel("pack_f16")?,
                rope: aux.kernel("rope_pos")?,
                fp8: aux.kernel("fake_fp8")?,
                ready: gm.g.event()?,
                done: aux.event()?,
                first: Once::new(),
            })
        };
        match init() {
            Ok(tp) => {
                self.attention = Some(tp);
                eprintln!(
                    "prefill attention TP enabled GPU{} + GPU{} (32+32 heads, 512 MiB)",
                    gm.g.ordinal, aux.ordinal
                );
                if auto_budget { BYTES } else { 0 }
            }
            Err(e) => {
                eprintln!("prefill attention TP off: {e}");
                0
            }
        }
    }
}

fn eligible(li: usize, n: usize, r0: usize) -> bool {
    li <= LAST_ENCODER && (1024..=CHUNK).contains(&n) && r0 == 0
}

pub(super) fn select(aux: &[Aux], li: usize, n: usize, r0: usize) -> Option<(&Aux, &AuxPrefill, &Attention)> {
    if !eligible(li, n, r0) {
        return None;
    }
    let [a] = aux else {
        return None;
    };
    let b = a.pre.as_ref()?;
    Some((a, b, b.attention.as_ref()?))
}

impl Attention {
    pub(super) fn run(
        &self,
        model: &GpuModel<'_>,
        h: &Gpu,
        b: &AuxPrefill,
        pb: &PrefillBufs,
        li: usize,
        n: usize,
        kcomp: usize,
    ) -> Result<()> {
        let g = &model.g;
        let l = &model.layers[li];
        let (w, hd) = (model.m.cfg.window, WIDTH);
        let compressed = model.m.layers[li].ratio > 0;
        let posr = pb.pos.ptr;
        let c = &model.m.cfg;
        // Reserve only Q and a single source KV image. All other buffers expire before MoE.
        let q = self.scratch.ptr;
        // go holds QR, Q-B and O-A. x16 holds selected indices, window KV and window indices.
        let wt = b.go.ptr + (CHUNK * c.q_lora * 4) as u64;
        let os = wt + (HALF_Q * c.q_lora * 17 / 16) as u64;
        let ix = b.x16.ptr;
        let win = ix + (CHUNK * c.idx_topk * 4) as u64;
        let wix = win + ((CHUNK + w) * WIDTH * 2) as u64;
        anyhow::ensure!(
            b.x16.bytes >= (wix - ix) as usize + CHUNK * w * 4
                && b.tx16.bytes >= 40 << 20
                && b.go.bytes >= 60 << 20
                && b.out.bytes >= 64 << 20
        );
        g.record(self.ready, false)?;
        h.bind();
        h.wait(self.ready, false)?;
        let weights = |mat: &DMat, base: u64, nrow: usize| -> Result<(u64, u64, i32)> {
            let (p, s, id) = mat.ptrs(nrow);
            let size = nrow * mat.cols;
            anyhow::ensure!(id == 1008 || id == 8);
            let sp = base + size as u64;
            {
                if id == 1008 {
                    h.peer_copy(g, false, base, p, size)?;
                    h.peer_copy(g, false, sp, s, size / 16)?;
                } else {
                    h.peer_copy(g, false, base, p, size * 17 / 16)?;
                }
            }
            Ok((base, if id == 1008 { sp } else { 0 }, id))
        };
        let (qw, qs, qi) = weights(&l.q_b, wt, 16384)?;

        let rope = |inv: bool| -> Result<()> {
            let f = if compressed { &model.freqs.1 } else { &model.freqs.0 };
            h.launch(
                self.rope,
                (n as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(q),
                    Arg::P(f.ptr),
                    Arg::I(32),
                    Arg::I(512),
                    Arg::I(c.rope_dim as i32),
                    Arg::I(16384),
                    Arg::P(posr),
                    Arg::I(inv as i32),
                ],
            )
        };
        let auxgemm =
            |id: i32, wp: u64, sp: u64, rows: usize, k: usize, x: u64, ld: usize, y: u64, ldy: usize| -> Result<()> {
                h.launch(
                    self.pack,
                    ((k as u32).div_ceil(256), n as u32, 1),
                    256,
                    0,
                    &[Arg::P(x), Arg::I(ld as i32), Arg::P(b.gx16.ptr), Arg::I(k as i32)],
                )?;
                h.launch(
                    dq_kernel(&b.k, id, k),
                    dq_grid(id, rows, k),
                    256,
                    0,
                    &[Arg::I(id), Arg::P(wp), Arg::P(sp), Arg::P(b.tx16.ptr), Arg::I(rows as i32), Arg::I(k as i32)],
                )?;
                h.gemm_f16(b.gx16.ptr, b.tx16.ptr, y, n, k, rows, ldy)
            };
        h.peer_copy(g, false, b.go.ptr, pb.qr.ptr, n * 1280 * 4)?;
        auxgemm(qi, qw, qs, 16384, 1280, b.go.ptr, 1280, q, 16384)?;
        rope(false)?;
        g.bind();
        let (wp, sp, id) = l.q_b.ptrs(0);
        model.gemm_raw(pb, id, wp, sp, 16384, 1280, false, pb.qr.ptr, pb.q.ptr, n)?;
        model.rope_rows(pb.q.ptr, 32, hd, compressed, posr, n, false)?;
        // Stage O-A behind Q-B on the peer while the main projection runs.
        let (ow, oss, oi) = weights(&l.o_a, os, 4096)?;
        let mut cp = 0;
        let mut acp = 0;
        if kcomp > 0 {
            let src = model.comp_src;
            let sc = &model.layers[src];
            cp = sc.comp_cache.as_ref().unwrap().ptr;
            acp = q + Q_BYTES as u64;
            // Reload at every source boundary, including after rewind/session restore.
            if li == src {
                let end = sc.n_comp;
                anyhow::ensure!(end <= MAX_ROWS && end * 1024 <= sc.comp_cache.as_ref().unwrap().bytes);
                if end > 0 {
                    h.peer_copy(g, false, acp, cp, end * 1024)?;
                }
            }
            h.peer_copy(g, false, ix, pb.compidx.ptr, n * kcomp * 4)?;
        }
        h.peer_copy(g, false, win, pb.wins.ptr, (w + n) * 1024)?;
        h.peer_copy(g, false, wix, pb.winidx.ptr, n * w * 4)?;
        self.kernel.launch(h, q, win, wix, w, acp, ix, kcomp, l.sinks.ptr + 128, q, n, 32, hd)?;
        g.bind();
        pb.attn_tc.launch(
            g,
            pb.q.ptr,
            pb.wins.ptr,
            pb.winidx.ptr,
            w,
            cp,
            pb.compidx.ptr,
            kcomp,
            l.sinks.ptr,
            pb.q.ptr,
            n,
            32,
            hd,
        )?;
        h.bind();
        rope(true)?;
        h.launch(self.fp8, ((n * 16384 / 256) as u32, 1, 1), 256, 0, &[Arg::P(q), Arg::I((n * 16384) as i32)])?;
        for i in 0..4 {
            let off = (i * 4096 * 1024) as u64;
            auxgemm(
                oi,
                ow + if oi == 8 { off * 17 / 16 } else { off },
                oss + off / 16,
                1024,
                4096,
                q + (i * 4096 * 4) as u64,
                16384,
                b.out.ptr + (i * 1024 * 4) as u64,
                4096,
            )?;
        }
        h.record(self.done, false)?;
        g.bind();
        model.rope_rows(pb.q.ptr, 32, hd, compressed, posr, n, true)?;
        model.fake_fp8(pb.q.ptr, n * 16384)?;
        for i in 0..4 {
            model.gemm_group(
                pb,
                &l.o_a,
                i * 1024,
                1024,
                4096,
                pb.q.ptr + (i * 4096 * 4) as u64,
                16384,
                pb.r.ptr + (i * 1024 * 4) as u64,
                8192,
                n,
            )?;
        }
        g.wait(self.done, false)?;
        g.peer_copy(h, false, pb.act16.ptr, b.out.ptr, n * 4096 * 4)?;
        g.copy_rows(pb.r.ptr + 16384, 32768, pb.act16.ptr, 16384, n)?;

        self.first.call_once(|| eprintln!("prefill attention TP dispatched {n} rows"));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn attention_requires_allowed_peer() {
        assert!(policy(false, CHUNK, MAX_ROWS, 2 << 30, true).is_err());
        assert!(policy(true, CHUNK, MAX_ROWS, 2 << 30, true).is_ok());
    }
    #[test]
    fn attention_memory_and_shape_limits() {
        assert!(policy(true, CHUNK, MAX_ROWS + 1, 2 << 30, true).is_err());
        assert!(policy(true, CHUNK * 2, MAX_ROWS, 2 << 30, true).is_err());
        assert!(policy(true, CHUNK, MAX_ROWS, BYTES, true).is_err());
        assert!(policy(true, CHUNK, MAX_ROWS, BYTES - 1, false).is_err());
        assert!(policy(true, CHUNK, MAX_ROWS, BYTES, false).is_ok());
        assert!(eligible(20, 4096, 0) && eligible(0, 1024, 0));
        assert!(!eligible(21, 4096, 0) && !eligible(2, 1023, 0) && !eligible(0, 2048, 1));
    }
}
