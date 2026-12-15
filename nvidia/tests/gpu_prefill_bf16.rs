#![cfg(feature = "cuda")]
use dsx::gpu::{Arg, Gpu};
use dsx::topk::{Rows, TopK};

#[test]
fn prefill_indexer_bf16_matches_reference() -> anyhow::Result<()> {
    let g = Gpu::new(0)?;
    let tk = TopK::new(&g)?;
    let mut seed = 927u64;
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 20001) as f32 / 10000. - 1.
    };
    // Match the model's fake FP4 on both inputs. Include a full query batch and partial key tiles.
    let size = 262144 * 128;
    let raw = g.upload(&(0..size).map(|_| rand()).collect::<Vec<_>>())?;
    let k = g.alloc(size * 2)?;
    let q = g.upload(&(0..256 * 4096).map(|_| rand()).collect::<Vec<_>>())?;
    for (ptr, len) in [(raw.ptr, size), (q.ptr, 256 * 4096)] {
        g.launch(g.kernel("fake_fp4")?, ((len / 256) as u32, 1, 1), 256, 0, &[Arg::P(ptr), Arg::I(len as i32), Arg::I(32), Arg::I(0)])?;
    }
    g.launch(g.kernel("store_bf16")?, ((size / 256) as u32, 1, 1), 256, 0, &[Arg::P(raw.ptr), Arg::P(k.ptr), Arg::I(size as i32)])?;
    drop(raw);
    for (n, count) in [(1usize, 2usize), (15, 4), (16, 3), (65, 7), (513, 256), (16385, 8), (32771, 4), (131073, 4), (262144, 5)] {
        let ns: Vec<i32> = (0..count).map(|i| n.saturating_sub(count - 1 - i) as i32).collect();
        let vis = g.upload(&ns)?;
        // All visible scores tie in the last query.
        let w = g.upload(&(0..count * 32).map(|i| if i / 32 == count - 1 { 0. } else { rand() }).collect::<Vec<_>>())?;
        let nb = n.div_ceil(8);
        let tmp = g.alloc(TopK::blocks_scratch(n, 8, 2048, count).max(TopK::topk_scratch(n, 512, count)).max(8))?;
        let mut expected = None;
        for tc in [false, true] {
            let score = g.upload(&vec![f32::NAN; n * count])?;
            let mask = g.alloc_zeroed(nb * count)?;
            let pos = g.alloc(count * 512 * 4)?;
            let rows = Rows { scores: score.ptr, lds: n, rows: count, ns: vis.ptr, n_max: n };
            let mut args = vec![Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(score.ptr), Arg::P(vis.ptr), Arg::I(n as i32)];
            if tc {
                g.launch(g.kernel("prefill_indexer_score_bf16")?, (n.div_ceil(64) as u32, count as u32, 1), 128, 0, &args)?;
            } else {
                args.extend([Arg::I(32), Arg::I(128)]);
                g.launch(g.kernel("indexer_score")?, (nb as u32, count as u32, 1), 256, 0, &args)?;
            }
            tk.blocks(&g, &rows, 8, 2048, mask.ptr, nb, tmp.ptr)?;
            tk.topk(&g, &rows, 512, 0, nb, 8, pos.ptr, 512, tmp.ptr)?;
            let result = (g.download::<u32>(score.ptr, n * count)?, g.download::<u8>(mask.ptr, nb * count)?, g.download::<i32>(pos.ptr, 512 * count)?);
            if let Some(reference) = &expected {
                assert!(&result == reference, "scores, masks or Top-K differ at length {n}");
            } else {
                expected = Some(result);
            }
        }
    }
    Ok(())
}
