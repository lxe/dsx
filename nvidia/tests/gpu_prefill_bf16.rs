#![cfg(feature = "cuda")]
use dsx::gpu::{Arg, Gpu};
use dsx::topk::{Rows, TopK};

// Different FP32 reduction orders can move a score across the selection boundary.
// Compare each selector to its own scores, including lower-position tie breaking.
// This requires identical selections across kernels whenever the margin is safe.
fn top(scores: &[f32], k: usize) -> Vec<usize> {
    let mut ids: Vec<_> = (0..scores.len()).filter(|&i| scores[i] != f32::NEG_INFINITY).collect();
    if ids.len() > k {
        ids.select_nth_unstable_by(k, |&i, &j| scores[j].partial_cmp(&scores[i]).unwrap().then(i.cmp(&j)));
        ids.truncate(k);
        ids.sort_unstable();
    }
    ids
}

fn close(x: f32, y: f32) -> bool {
    // Unit-scale fake-FP4 fixtures, with an absolute allowance near cancellation.
    x.is_finite() && y.is_finite() && (x - y).abs() <= 1e-4 + 1e-5 * x.abs().max(y.abs())
}

fn check_pos(scores: &[f32], pos: &[i32]) {
    let mut expected: Vec<_> = top(scores, pos.len()).into_iter().map(|i| i as i32).collect();
    expected.resize(pos.len(), -1);
    assert_eq!(pos, expected);
}

#[test]
fn selection_boundary() {
    let a = [1.0, 1.000001, 0.0];
    let b = [1.000001, 1.0, 0.0];
    assert!(close(a[0], b[0]) && close(a[1], b[1]));
    assert!(!close(1.0, 1.1) && !close(0.0, f32::NAN));
    assert_ne!(top(&a, 1), top(&b, 1));
    assert_eq!(top(&a, 2), top(&b, 2));
    assert_eq!(top(&[0.0, -0.0, 0.0], 2), [0, 1]);
}

#[test]
fn prefill_indexer_bf16_matches_reference() -> anyhow::Result<()> {
    let g = Gpu::new(0)?;
    if g.is_pre_sm80() { return Ok(()); }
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
    for (n, count) in [(1usize, 2usize), (15, 4), (16, 3), (65, 7), (513, 256), (16385, 8), (32768, 256), (32771, 4), (131073, 4), (262144, 5)] {
        let ns: Vec<i32> = (0..count).map(|i| n.saturating_sub(count - 1 - i) as i32).collect();
        let vis = g.upload(&ns)?;
        // All visible scores tie in the last query.
        let w = g.upload(&(0..count * 32).map(|i| if i / 32 == count - 1 { 0. } else { rand() }).collect::<Vec<_>>())?;
        let nb = n.div_ceil(8);
        let tmp = g.alloc(TopK::blocks_scratch(n, 8, 2048, count).max(TopK::topk_scratch(n, 512, count)).max(8))?;
        let mut expected: Option<Vec<f32>> = None;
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
            let scores = g.download::<f32>(score.ptr, n * count)?;
            let masks = g.download::<u8>(mask.ptr, nb * count)?;
            let positions = g.download::<i32>(pos.ptr, 512 * count)?;
            for (t, &len) in ns.iter().enumerate() {
                let row = &scores[t * n..(t + 1) * n];
                let (visible, hidden) = row.split_at(len as usize);
                assert!(hidden.iter().all(|&x| x == f32::NEG_INFINITY));
                assert!(visible.iter().all(|x| x.is_finite()));
                if let Some(reference) = &expected {
                    for (i, &x) in visible.iter().enumerate() {
                        assert!(close(reference[t * n + i], x), "score n={n} t={t} i={i}");
                    }
                }
                check_pos(visible, &positions[t * 512..(t + 1) * 512]);
                let mut blocks: Vec<_> = visible.chunks(8).map(|b| b.iter().copied().fold(f32::NEG_INFINITY, f32::max)).collect();
                if let Some(last) = blocks.last_mut() {
                    *last = f32::INFINITY;
                }
                let mut keep = vec![0u8; nb];
                for i in top(&blocks, 2048) {
                    keep[i] = 1;
                }
                assert_eq!(&masks[t * nb..(t + 1) * nb], keep);
            }
            if !tc {
                expected = Some(scores);
                continue;
            }
            if n <= 16384 { continue; }
            let ids = g.alloc(count * 2048 * 4)?;
            let pairs = g.alloc(count * 16384 * 8)?;
            g.launch(g.kernel("pf_keep_ids")?, (count as u32, 1, 1), 1024, 0, &[
                Arg::P(mask.ptr), Arg::I(nb as i32), Arg::P(vis.ptr), Arg::P(ids.ptr),
            ])?;
            g.launch(g.kernel("pf_packed_tc")?, (256, count as u32, 1), 128, 0, &[
                Arg::P(q.ptr), Arg::P(k.ptr), Arg::P(w.ptr), Arg::P(pairs.ptr), Arg::P(vis.ptr), Arg::P(ids.ptr),
            ])?;
            tk.prefill_packed(&g, count, pairs.ptr, pos.ptr)?;
            let packed = g.download::<u32>(pairs.ptr, count * 16384 * 2)?;
            let positions = g.download::<i32>(pos.ptr, count * 512)?;
            for (t, &len) in ns.iter().enumerate() {
                let mut row = vec![f32::NEG_INFINITY; len as usize];
                let mut pairs = packed[t * 32768..(t + 1) * 32768].chunks_exact(2);
                for (i, x) in row.iter_mut().enumerate() {
                    if masks[t * nb + i / 8] == 0 { continue; }
                    let pair = pairs.next().unwrap();
                    assert_eq!(pair[1], i as u32);
                    // Invert tk_key. A padded pair must never be a visible key.
                    let key = pair[0];
                    *x = f32::from_bits(if key >> 31 == 0 { !key } else { key ^ 0x80000000 });
                    assert!(close(scores[t * n + i], *x), "packed score n={n} t={t} i={i}");
                }
                assert!(pairs.all(|pair| pair[0] == 0x007fffff));
                check_pos(&row, &positions[t * 512..(t + 1) * 512]);
            }
        }
    }
    Ok(())
}
