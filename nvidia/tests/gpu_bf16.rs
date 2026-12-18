#![cfg(feature = "cuda")]
use dsx::gpu::*;
use dsx::topk::{Rows, TopK};

#[test]
fn decode_bf16_indexer() -> anyhow::Result<()> {
    let g = Gpu::new(0)?;
    let tk = TopK::new(&g)?;
    let mut seed = 927u64;
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 20001) as f32 / 10000. - 1.
    };
    // Use the decode quantizer on both inputs. Arbitrary FP32 queries lose bits on conversion.
    let size = 262144 * 128;
    let raw = g.upload(&(0..size).map(|_| rand()).collect::<Vec<_>>())?;
    let k = g.alloc(size * 2)?;
    let q = g.upload(&(0..4096).map(|_| rand()).collect::<Vec<_>>())?;
    for (ptr, len) in [(raw.ptr, size), (q.ptr, 4096)] {
        g.launch(g.kernel("fake_fp4")?, ((len / 256) as u32, 1, 1), 256, 0, &[Arg::P(ptr), Arg::I(len as i32), Arg::I(32), Arg::I(0)])?;
    }
    g.launch(g.kernel("store_bf16")?, ((size / 256) as u32, 1, 1), 256, 0, &[Arg::P(raw.ptr), Arg::P(k.ptr), Arg::I(size as i32)])?;
    let pos = g.alloc(512 * 4)?;
    let ids = g.alloc(2048 * 4)?;
    let pairs = g.alloc(16384 * 8)?;
    // A different weighting at the consumer makes the candidate mask observable.
    let consumer = g.upload(&(0..32).map(|i| (i as f32 - 16.) / 16.).collect::<Vec<_>>())?;
    for (n, hide, tied) in [
        (15usize, 0, false), (16, 1, false), (63, 0, false), (8192, 0, false), (16384, 0, false), (16385, 0, false),
        (32768, 0, false), (32769, 0, false),
        (32776, 8, false), (32779, 4, false), (32783, 0, false), (32831, 11, false), (131071, 0, false), (65536, 0, false), (131072, 0, false), (131073, 6000, true), (262143, 262139, true), (262144, 0, false),
    ] {
        let w = g.upload(&(0..32).map(|_| if tied { 0. } else { rand() }).collect::<Vec<_>>())?;
        let vis = g.upload(&[(n - hide) as i32])?;
        let score = g.alloc(n * 4)?;
        let nb = n.div_ceil(8);
        let mask = g.alloc(nb)?;
        let tmp = g.alloc(TopK::blocks_scratch(n, 8, 2048, 1).max(TopK::topk_scratch(n, 512, 1)).max(8))?;
        let rows = Rows { scores: score.ptr, lds: n, rows: 1, ns: 0, n_max: n };
        let mut expected = None;
        for path in 0..3 {
            let tc = path != 0;
            let fused = tc && nb > 4096;
            let mut args = vec![Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(score.ptr), Arg::P(vis.ptr), Arg::I(n as i32)];
            if tc {
                args.push(Arg::P(if fused { tmp.ptr } else { 0 }));
                launch_bf16(&g, path, n, &args)?;
            } else {
                args.extend([Arg::I(32), Arg::I(128)]);
                g.launch(g.kernel("indexer_score")?, (nb as u32, 1, 1), 256, 0, &args)?;
            }
            if fused {
                tk.blocks_from_maxima(&g, &rows, 8, 2048, mask.ptr, nb, tmp.ptr)?;
            } else {
                tk.blocks(&g, &rows, 8, 2048, mask.ptr, nb, tmp.ptr)?;
            }
            tk.topk(&g, &rows, 512, 0, nb, 8, pos.ptr, 512, tmp.ptr)?;
            let result = (g.download::<u32>(score.ptr, n)?, g.download::<u8>(mask.ptr, nb)?, g.download::<i32>(pos.ptr, 512)?);
            if let Some(reference) = &expected {
                assert!(&result == reference, "scores, mask or Top-K differ at length {n}");
            } else {
                expected = Some(result);
            }
            if tc && n > dsx::topk::CHUNK {
                // Rebuild the maxima after Top-K has reused the scratch buffer.
                if fused {
                    launch_bf16(&g, path, n, &args)?;
                    tk.block_ids_from_maxima(&g, &rows, ids.ptr, tmp.ptr)?;
                } else {
                    tk.block_ids(&g, &rows, ids.ptr, tmp.ptr)?;
                }
                let kept: Vec<_> = expected.as_ref().unwrap().1.iter().enumerate()
                    .filter_map(|(i, &b)| (b != 0).then_some(i as i32)).collect();
                let selected: Vec<_> = g.download::<i32>(ids.ptr, 2048)?.into_iter().filter(|&i| i != -1).collect();
                assert_eq!(kept, selected, "BF16 block IDs n={n} path={path}");
                // The producer always selects over its full row, even when it emits IDs.
                tk.topk(&g, &rows, 512, 0, nb, 8, pos.ptr, 512, tmp.ptr)?;
                assert_eq!(expected.as_ref().unwrap().2, g.download::<i32>(pos.ptr, 512)?);
                g.launch(g.kernel("indexer_score")?, (nb as u32, 1, 1), 256, 0, &[
                    Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(consumer.ptr), Arg::P(score.ptr),
                    Arg::P(vis.ptr), Arg::I(n as i32), Arg::I(32), Arg::I(128),
                ])?;
                tk.topk(&g, &rows, 512, mask.ptr, nb, 8, pos.ptr, 512, tmp.ptr)?;
                let reference = g.download::<i32>(pos.ptr, 512)?;
                for kernel in ["indexer_compact", "indexer_compact_vec"] {
                    g.launch(g.kernel(kernel)?, (2048, 1, 1), 256, 0, &[
                        Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(consumer.ptr), Arg::P(pairs.ptr),
                        Arg::P(vis.ptr), Arg::I(n as i32), Arg::P(ids.ptr),
                    ])?;
                    tk.packed_positions(&g, pairs.ptr, 512, pos.ptr)?;
                    assert_eq!(reference, g.download::<i32>(pos.ptr, 512)?, "{kernel} n={n} path={path}");
                }
            }
            g.htod_sync(score.ptr, &vec![f32::NAN; n])?;
            g.htod_sync(mask.ptr, &vec![2u8; nb])?;
            g.htod_sync(pos.ptr, &[-1i32; 512])?;
        }
    }
    Ok(())
}

fn launch_bf16(g: &Gpu, path: usize, n: usize, args: &[Arg]) -> anyhow::Result<()> {
    let (kernel, blocks) = if path == 2 {
        ("indexer_score_bf16_parallel", (n & !15).div_ceil(64) + usize::from(n % 16 != 0))
    } else {
        ("indexer_score_bf16", n.div_ceil(64))
    };
    g.launch(g.kernel(kernel)?, (blocks as u32, 1, 1), 128, 0, args)
}
