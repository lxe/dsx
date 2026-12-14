#![cfg(feature = "cuda")]
//! Compare decode scoring and original Top-K positions against the full masked path.
use dsx::gpu::*;
use dsx::topk::{CHUNK, Rows, TopK};

#[test]
fn decode_indexer() -> anyhow::Result<()> {
    let g = Gpu::new(0)?;
    let tk = TopK::new(&g)?;
    let mut seed = 927u64;
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 20001) as f32 / 10000. - 1.
    };
    let k = g.upload(&(0..262144 * 128).map(|_| half::bf16::from_f32(rand())).collect::<Vec<_>>())?;
    let q = g.upload(&(0..4096).map(|_| rand()).collect::<Vec<_>>())?;
    let ids = g.alloc(2048 * 4)?;
    let pairs = g.alloc(CHUNK * 8)?;
    let pos = g.alloc(512 * 4)?;
    // (length, invisible suffix, all scores tied)
    for (n, hide, tied) in [
        (8192usize, 0, false), (16384, 0, false), (16385, 0, false), (32768, 0, false),
        (32771, 11, false), (65536, 0, false), (131072, 0, false), (131073, 0, false),
        (262144, 0, false), (32769, 0, true), (131073, 6000, true), (262143, 262139, true),
    ] {
        let w = g.upload(&(0..32).map(|_| if tied { 0. } else { rand() }).collect::<Vec<_>>())?;
        let vis = g.upload(&[(n - hide) as i32])?;
        let score = g.alloc(n * 4)?;
        let nb = n.div_ceil(8);
        let mask = g.alloc(nb)?;
        let tmp = g.alloc(TopK::blocks_scratch(n, 8, 2048, 1).max(TopK::topk_scratch(n, 512, 1)).max(8))?;
        let rows = Rows { scores: score.ptr, lds: n, rows: 1, ns: 0, n_max: n };
        g.launch(
            g.kernel("indexer_score")?, (nb as u32, 1, 1), 256, 0,
            &[Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(score.ptr), Arg::P(vis.ptr), Arg::I(n as i32), Arg::I(32), Arg::I(128)],
        )?;
        let dense = g.alloc(n * 4)?;
        g.launch(
            g.kernel("indexer_score_vec")?, (nb as u32, 1, 1), 256, 0,
            &[Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(dense.ptr), Arg::P(vis.ptr), Arg::I(n as i32), Arg::I(32), Arg::I(128)],
        )?;
        assert_eq!(g.download::<u32>(score.ptr, n)?, g.download::<u32>(dense.ptr, n)?, "scores n={n}");
        tk.blocks(&g, &rows, 8, 2048, mask.ptr, nb, tmp.ptr)?;
        tk.topk(&g, &rows, 512, mask.ptr, nb, 8, pos.ptr, 512, tmp.ptr)?;
        let reference = g.download::<i32>(pos.ptr, 512)?;
        tk.block_ids(&g, &rows, ids.ptr, tmp.ptr)?;
        let kept: Vec<_> = g.download::<u8>(mask.ptr, nb)?.into_iter().enumerate().filter_map(|(i, b)| (b != 0).then_some(i as i32)).collect();
        let selected: Vec<_> = g.download::<i32>(ids.ptr, 2048)?.into_iter().filter(|&i| i != -1).collect();
        assert_eq!(kept, selected, "block IDs n={n}");
        for kernel in ["indexer_compact", "indexer_compact_vec"] {
            g.launch(
                g.kernel(kernel)?, (2048, 1, 1), 256, 0,
                &[Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(pairs.ptr), Arg::P(vis.ptr), Arg::I(n as i32), Arg::P(ids.ptr)],
            )?;
            tk.packed_positions(&g, pairs.ptr, 512, pos.ptr)?;
            assert_eq!(reference, g.download::<i32>(pos.ptr, 512)?, "{kernel} positions n={n}");
        }
    }
    Ok(())
}
