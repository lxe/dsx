#![cfg(feature = "cuda")]
use dsx::gpu::*;

#[test]
fn q8_output_matches_generic_bits() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 937u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for (n, k, groups, generic, specialized, threads) in [
        (8192usize, 4096usize, 8, "gemv_q8g_bf", "gemv_q8g_bf_oa", 64u32),
        (5120, 8192, 1, "gemv_q8r1", "gemv_q8r1_ob", 512),
    ] {
        let w = g.upload(&(0..n * k).map(|_| rnd() as i8).collect::<Vec<_>>()).unwrap();
        let d = g.upload(&(0..n * k / 32).map(|_| half::f16::from_f32((1 + rnd() % 63) as f32 * 0.0003)).collect::<Vec<_>>()).unwrap();
        let x = g.upload(&(0..groups * k).map(|_| (rnd() % 10007) as f32 / 5003.0 - 1.0).collect::<Vec<_>>()).unwrap();
        let run = |name, block: u32| {
            let y = g.upload(&vec![f32::NAN; n]).unwrap();
            let mut args = vec![Arg::P(w.ptr), Arg::P(x.ptr), Arg::P(y.ptr)];
            if name == generic {
                args.extend([Arg::I(n as i32), Arg::I(k as i32)]);
                if groups == 1 {
                    args.extend([Arg::I(1), Arg::I(k as i32), Arg::I(n as i32)]);
                } else {
                    args.extend([Arg::I((n / groups) as i32), Arg::I(k as i32)]);
                }
            }
            args.push(Arg::P(d.ptr));
            g.launch(g.kernel(name).unwrap(), (n as u32 / (block / 32), 1, 1), block, 0, &args).unwrap();
            g.download::<f32>(y.ptr, n).unwrap()
        };
        let reference = run(generic, 128);
        let actual = run(specialized, threads);
        for (i, (a, b)) in reference.iter().zip(actual).enumerate() {
            assert!(a.is_finite());
            assert_eq!(a.to_bits(), b.to_bits(), "{specialized} row {i}");
        }
    }
}

fn q8_inputs(g: &Gpu, n: usize, k: usize, salt: usize) -> anyhow::Result<(Buf, Buf, Buf)> {
    let w = g.upload(&(0..n * k).map(|i| ((i * 43 + i / 17 + salt) % 255) as i8).collect::<Vec<_>>())?;
    let d = g.upload(&(0..n * k / 32).map(|i| half::f16::from_f32((1 + (i + salt) % 63) as f32 * 0.0003)).collect::<Vec<_>>())?;
    let x = g.upload(&(0..k).map(|i| ((i * 37) % 91) as f32 * 0.01 - 0.4).collect::<Vec<_>>())?;
    Ok((w, d, x))
}

#[test]
fn q8_ob_post_matches_separate_kernels() -> anyhow::Result<()> {
    let g = Gpu::new(0)?;
    let (w, d, x) = q8_inputs(&g, 5120, 8192, 5)?;
    let mix = g.upload(&(0..24).map(|i| (i as f32 - 9.) * 0.01).collect::<Vec<_>>())?;
    let run = |fused| -> anyhow::Result<_> {
        let h = g.upload(&(0..4 * 5120).map(|i| (i % 31) as f32 * 0.01).collect::<Vec<_>>())?;
        let y = g.upload(&vec![f32::NAN; 5120])?;
        let mut args = vec![Arg::P(w.ptr), Arg::P(x.ptr), Arg::P(y.ptr), Arg::P(d.ptr)];
        if fused {
            args.extend([Arg::P(h.ptr), Arg::P(mix.ptr)]);
            g.launch(g.kernel("gemv_q8r1_ob_post")?, (320, 1, 1), 512, 0, &args)?;
        } else {
            g.launch(g.kernel("gemv_q8r1_ob")?, (320, 1, 1), 512, 0, &args)?;
            g.launch(g.kernel("hc_post_mb")?, (20, 1, 1), 256, 0,
                &[Arg::P(h.ptr), Arg::P(y.ptr), Arg::P(mix.ptr), Arg::I(5120)])?;
        }
        Ok((g.download::<u32>(y.ptr, 5120)?, g.download::<u32>(h.ptr, 4 * 5120)?))
    };
    assert!(run(false)? == run(true)?, "OB output or residual differs");
    Ok(())
}

#[test]
fn q8_qb_rotate_matches_separate_rope() -> anyhow::Result<()> {
    let g = Gpu::new(0)?;
    let (w, d, x) = q8_inputs(&g, 32768, 1280, 17)?;
    let freq = g.upload(&(0..32).map(|i| 10000f32.powf(-(i as f32) / 32.)).collect::<Vec<_>>())?;
    for pos in [0, 37, 32768, 131071] {
        let a = g.upload(&vec![f32::NAN; 32768])?;
        let b = g.upload(&vec![f32::NAN; 32768])?;
        g.launch(g.kernel("gemv_q8r1")?, (8192, 1, 1), 128, 0,
            &[Arg::P(w.ptr), Arg::P(x.ptr), Arg::P(a.ptr), Arg::I(32768), Arg::I(1280), Arg::I(1),
              Arg::I(1280), Arg::I(32768), Arg::P(d.ptr)])?;
        g.launch(g.kernel("rope")?, (1, 8, 1), 256, 0,
            &[Arg::P(a.ptr), Arg::P(freq.ptr), Arg::I(64), Arg::I(512), Arg::I(64), Arg::I(32768), Arg::I(pos), Arg::I(0)])?;
        g.launch(g.kernel("gemv_q8r1_rope_256")?, (4096, 1, 1), 256, 0,
            &[Arg::P(w.ptr), Arg::P(x.ptr), Arg::P(b.ptr), Arg::I(32768), Arg::I(1280),
              Arg::P(d.ptr), Arg::P(freq.ptr), Arg::I(512), Arg::I(64), Arg::I(pos)])?;
        let reference = g.download::<f32>(a.ptr, 32768)?;
        let actual = g.download::<f32>(b.ptr, 32768)?;
        for (i, (&a, b)) in reference.iter().zip(actual).enumerate() {
            assert!(a.is_finite() && b.is_finite());
            if i % 512 < 448 || pos == 0 {
                assert_eq!(a.to_bits(), b.to_bits(), "pos={pos}, row={i}");
            } else {
                // FMA contraction can differ. Bound the error by the scale of the rotated pair.
                let scale = a.abs() + reference[i ^ 1].abs();
                assert!((a - b).abs() <= 8. * f32::EPSILON * scale.max(1.), "pos={pos}, row={i}");
            }
        }
    }
    Ok(())
}

#[test]
fn shared_q8_gu_matches_generic_bits() -> anyhow::Result<()> {
    let g = Gpu::new(0)?;
    let (gate, gs, x) = q8_inputs(&g, 2304, 5120, 27)?;
    let (up, us, _) = q8_inputs(&g, 2304, 5120, 99)?;
    for n in [2301u32, 2304] {
        let run = |name: &str, warps: u32| -> anyhow::Result<_> {
            let out = g.upload(&vec![f32::NAN; 2304])?;
            g.launch(g.kernel(name)?, (n.div_ceil(warps), 1, 1), warps * 32, 0,
                &[Arg::P(gate.ptr), Arg::P(gs.ptr), Arg::P(up.ptr), Arg::P(us.ptr), Arg::P(x.ptr),
                  Arg::P(out.ptr), Arg::I(n as i32), Arg::I(5120), Arg::F(10.)])?;
            g.download::<u32>(out.ptr, 2304)
        };
        let actual = run("gemv_q8r_gu_256", 8)?;
        assert!(actual == run("gemv_q8r_gu", 4)?);
        assert!(actual[..n as usize].iter().all(|&v| f32::from_bits(v).is_finite()));
        assert!(actual[n as usize..].iter().all(|&v| f32::from_bits(v).is_nan()));
    }
    Ok(())
}
