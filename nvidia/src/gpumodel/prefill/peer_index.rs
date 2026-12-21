//! Split dense encoder queries. Each GPU sees all visible keys for its rows.
use super::{Arg, Buf, Gpu, IndexPeer, Kernel, Result, index_partition, index_selection_fits};
use crate::topk::{Rows, TopK};

pub(super) struct IndexWorker<'a> {
    pub g: &'a Gpu,
    pub ev: &'a IndexPeer,
    pub keys: &'a Buf,
    pub scores: &'a Buf,
    pub q: &'a Buf,
    pub weights: &'a Buf,
    pub ns: &'a Buf,
    pub selected: &'a Buf,
}

pub(super) struct IndexTile {
    pub q: u64,
    pub weights: u64,
    pub keys: u64,
    pub ns: u64,
    pub scores: u64,
    pub out: u64,
    pub keep: Option<u64>,
    pub mask: u64,
    pub rows: usize,
    pub n_max: usize,
    pub nhh: usize,
    pub id: usize,
    pub nbmax: usize,
    pub k: usize,
    pub bs: usize,
    pub candidates: usize,
}

impl IndexTile {
    fn scratch(&self, rows: usize) -> usize {
        let blocks = if self.keep.is_some() {
            TopK::blocks_scratch(self.n_max, self.bs, self.candidates, rows)
        } else { 0 };
        TopK::topk_scratch(self.n_max, self.k, rows).max(blocks)
    }

    fn score(&self, g: &Gpu, kernel: Kernel, rows: usize) -> Result<()> {
        g.launch(kernel, ((self.n_max as u32).div_ceil(8), rows as u32, 1), 256, 0, &[
            Arg::P(self.q), Arg::P(self.keys), Arg::P(self.weights), Arg::P(self.scores),
            Arg::P(self.ns), Arg::I(self.n_max as i32), Arg::I(self.nhh as i32), Arg::I(self.id as i32),
        ])
    }

    fn pick(&self, g: &Gpu, topk: &TopK, rows: usize, scratch: &Buf) -> Result<()> {
        let rr = Rows { scores: self.scores, lds: self.n_max, rows, ns: self.ns, n_max: self.n_max };
        if let Some(keep) = self.keep {
            topk.blocks(g, &rr, self.bs, self.candidates, keep, self.nbmax, scratch.ptr)?;
        }
        topk.topk(g, &rr, self.k, self.mask, self.nbmax, self.bs, self.out, self.k, scratch.ptr)
    }

    pub(super) fn select(&self, main: &Gpu, kernel: Kernel, topk: &TopK, scratch: &Buf,
                         worker: Option<&IndexWorker<'_>>, copied: &mut usize) -> Result<()> {
        let need = self.scratch(self.rows);
        anyhow::ensure!(need <= scratch.bytes, "top-k scratch: {need} bytes needed, {} allocated", scratch.bytes);
        let split = worker.and_then(|w| {
            let rows = index_partition(self.rows, self.n_max, [
                w.keys.bytes, w.scores.bytes, w.q.bytes, w.weights.bytes, w.ns.bytes,
            ])?;
            Some((w, rows))
        });
        let Some((w, remote)) = split else {
            self.score(main, kernel, self.rows)?;
            return self.pick(main, topk, self.rows, scratch);
        };

        let local = self.rows - remote;
        main.record(w.ev.inputs_ready, false)?;
        self.score(main, kernel, local)?;
        let g = w.g;
        g.bind();
        g.wait(w.ev.inputs_ready, false)?;
        if *copied < self.n_max {
            let off = (*copied * 256) as u64;
            g.peer_copy(main, false, w.keys.ptr + off, self.keys + off, (self.n_max - *copied) * 256)?;
            *copied = self.n_max;
        }
        for (dst, src, stride) in [
            (w.q.ptr, self.q, self.nhh * self.id * 4),
            (w.weights.ptr, self.weights, self.nhh * 4),
            (w.ns.ptr, self.ns, 4),
        ] {
            g.peer_copy(main, false, dst, src + (local * stride) as u64, remote * stride)?;
        }
        // After scoring, query storage becomes selection scratch and weights become masks.
        let other = IndexTile {
            q: w.q.ptr, keys: w.keys.ptr, weights: w.weights.ptr, scores: w.scores.ptr,
            ns: w.ns.ptr, out: w.selected.ptr, keep: self.keep.map(|_| w.weights.ptr),
            rows: remote, ..*self
        };
        other.score(g, w.ev.score, remote)?;
        let select = index_selection_fits(remote, self.k, self.keep.map_or(0, |_| self.nbmax),
                                           self.scratch(remote), [w.q.bytes, w.selected.bytes, w.weights.bytes]);
        if select {
            other.pick(g, &w.ev.topk, remote, w.q)?;
            if let Some(keep) = self.keep {
                g.peer_copy(main, true, keep + (local * self.nbmax) as u64, w.weights.ptr, remote * self.nbmax)?;
            }
            g.peer_copy(main, true, self.out + (local * self.k * 4) as u64, w.selected.ptr, remote * self.k * 4)?;
        } else {
            g.peer_copy(main, true, self.scores + (local * self.n_max * 4) as u64,
                        w.scores.ptr, remote * self.n_max * 4)?;
        }
        g.record(w.ev.index_ready, false)?;
        main.bind();
        if select {
            self.pick(main, topk, local, scratch)?;
            main.wait(w.ev.index_ready, false)
        } else {
            main.wait(w.ev.index_ready, false)?;
            self.pick(main, topk, self.rows, scratch)
        }
    }
}

#[test]
#[ignore = "requires two CUDA GPUs with peer access"]
fn peer_index_matches_single_gpu() -> Result<()> {
    let main = Gpu::new_with(0, false)?;
    let aux = Gpu::new_with(1, false)?;
    main.probe_peer(&aux, false)?;
    let kernel = main.kernel("indexer_score")?;
    let topk = TopK::new(&main)?;
    let rows = 129;
    let max_keys = 8256;
    let q = main.upload(&(0..rows * 4096).map(|i| (i % 31) as f32 - 14.0).collect::<Vec<_>>())?;
    let weights = main.upload(&vec![1.0f32; rows * 32])?;
    let keys = main.upload(&(0..max_keys * 128).map(|i| 0x3f00 + (i % 157) as u16).collect::<Vec<_>>())?;
    let ns = main.alloc(rows * 4)?;
    let scores = main.alloc(rows * max_keys * 4)?;
    let out = main.alloc(rows * 512 * 4)?;
    let keep = main.alloc(rows * 1032)?;
    let scratch = main.alloc(1 << 20)?;
    aux.bind();
    let ev = IndexPeer {
        score: aux.kernel("indexer_score")?, topk: TopK::new(&aux)?,
        inputs_ready: main.event()?, index_ready: aux.event()?,
    };
    let worker = IndexWorker {
        g: &aux, ev: &ev, keys: &aux.alloc(keys.bytes)?, scores: &aux.alloc(scores.bytes)?,
        q: &aux.alloc(q.bytes)?, weights: &aux.alloc(keep.bytes)?, ns: &aux.alloc(ns.bytes)?,
        selected: &aux.alloc(out.bytes)?,
    };
    let small = aux.alloc(4)?;
    let mut copied = 0;
    for n_max in [8192, max_keys] {
        let lengths: Vec<i32> = (0..rows).map(|r| (n_max - (rows - 1 - r) / 2) as i32).collect();
        main.htod_sync(ns.ptr, &lengths)?;
        let tile = IndexTile {
            q: q.ptr, weights: weights.ptr, keys: keys.ptr, scores: scores.ptr, ns: ns.ptr,
            out: out.ptr, keep: Some(keep.ptr), mask: 0, rows, n_max,
            nhh: 32, id: 128, nbmax: 1032, k: 512, bs: 8, candidates: 256,
        };
        tile.select(&main, kernel, &topk, &scratch, None, &mut 0)?;
        let picks = main.download::<i32>(out.ptr, rows * tile.k)?;
        let masks = main.download::<u8>(keep.ptr, keep.bytes)?;
        // Exercise both local selection and the score-return fallback.
        for w in [&worker, &IndexWorker { selected: &small, ..worker }] {
            main.memset(out.ptr, out.bytes)?;
            main.memset(keep.ptr, keep.bytes)?;
            main.memset(scores.ptr, scores.bytes)?;
            tile.select(&main, kernel, &topk, &scratch, Some(w), &mut copied)?;
            assert_eq!(copied, n_max);
            assert_eq!(picks, main.download::<i32>(out.ptr, rows * tile.k)?);
            let got = main.download::<u8>(keep.ptr, keep.bytes)?;
            for (row, n) in lengths.iter().enumerate() {
                let start = row * tile.nbmax;
                let end = start + (*n as usize).div_ceil(tile.bs);
                assert_eq!(masks[start..end], got[start..end]);
            }
        }
    }
    Ok(())
}
