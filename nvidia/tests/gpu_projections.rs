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
