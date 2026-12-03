//! Looped DeepSeek-V4.1 in the CPU reference (`Model::ref_step`): the recurrent-depth loop adapter of
//! [Looped-DeepSeek-V4.1-Flash](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash) (Jason Titus, MIT).
//!
//! The base model stays as it is. Layers `core.0..core.1` (24..36) run `passes` times per token: pass 0 is the stock
//! model; each later pass starts from the anchor (the four hyper-connection streams leaving layer 23) mixed with the
//! previous pass's output by a gated "workspace entry", runs the core layers with rank-16 LoRA on eight sites
//! (wq_a, wkv, wq_b, the eight wo_a groups, wo_b, shared expert w1/w3/w2) and its own 128-token window rings. The coda
//! layers (36..39) run once, with their own LoRA when passes > 1. Routed experts and the router are untouched.
//! Math as in the adapter's `vllm_loop/dsv41_loop/math_ops.py` and `plugin.py`.
//!
//! Off unless `DSX_LOOP=<adapter dir>` (the dir holding loop.json, entry.safetensors, core/ and coda/):
//! `DSX_LOOP_PASSES` (default 2; 1 = stock), `DSX_LOOP_CD=<omega>` (LoopCD-Hidden before the coda, default 0),
//! `DSX_LOOP_ANCHOR_ONLY=1` (entry reads only the anchor: separates the loop state from the LoRA capacity),
//! `DSX_LOOP_ZERO=1` (entry gates and every LoRA B zeroed: must reproduce the stock model bit for bit).

use crate::numerics::round_bf16;
use crate::safetensors::SafeTensors;
use anyhow::{Context, Result, ensure};
use std::collections::HashMap;
use std::path::Path;
use std::sync::OnceLock;

const ENTRY_EPS: f32 = 1e-6;

/// One low-rank update `y += scale * (x A) B`, A [in][r] and B [r][out] (the trainer's layout), f32.
pub struct Lora {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub inp: usize,
    pub out: usize,
    pub r: usize,
}

impl Lora {
    fn load(st: &SafeTensors, pa: &str, pb: &str) -> Result<Lora> {
        let (a, sa) = f32s(st, pa)?;
        let (b, sb) = f32s(st, pb)?;
        ensure!(sa.len() == 2 && sb.len() == 2 && sa[1] == sb[0], "{pa}: shapes {sa:?} {sb:?}");
        Ok(Lora { a, b, inp: sa[0], out: sb[1], r: sa[1] })
    }

    /// `round_bf16(scale * (x A) B)` added onto `y` (the delta is computed in f32 and rounded once, as the adapter does)
    pub fn add(&self, x: &[f32], scale: f32, y: &mut [f32]) {
        assert_eq!(x.len(), self.inp, "lora input");
        assert_eq!(y.len(), self.out, "lora output");
        let mut z = vec![0f32; self.r];
        for (i, &xv) in x.iter().enumerate() {
            let row = &self.a[i * self.r..(i + 1) * self.r];
            for k in 0..self.r {
                z[k] += xv * row[k];
            }
        }
        let mut d = vec![0f32; self.out];
        for k in 0..self.r {
            let row = &self.b[k * self.out..(k + 1) * self.out];
            for j in 0..self.out {
                d[j] += z[k] * row[j];
            }
        }
        for j in 0..self.out {
            y[j] += round_bf16(d[j] * scale);
        }
    }
}

/// The eight LoRA sites of one adapted layer.
pub struct LayerLora {
    pub wq_a: Lora,
    pub wkv: Lora,
    pub wq_b: Lora,
    pub wo_a: Vec<Lora>,
    pub wo_b: Lora,
    pub w1: Lora,
    pub w3: Lora,
    pub w2: Lora,
    pub scale: f32,
}

/// The workspace entry of one pass: gs, gm f32 [hc][hidden], a [2 hidden][rank], b [rank][hidden].
pub struct Entry {
    pub gs: Vec<f32>,
    pub gm: Vec<f32>,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub rank: usize,
}

pub struct Loop {
    pub core: (usize, usize),
    pub passes: usize,
    pub trained_passes: usize,
    pub entries: Vec<Entry>,
    pub core_lora: HashMap<usize, LayerLora>,
    pub coda_lora: HashMap<usize, LayerLora>,
    pub cd_omega: f32,
    /// DSX_LOOP_FOLD=1: skip the core's stock pass 0 (anchor-only entries never read it), so the core runs `passes - 1`
    /// times, each with the LoRA
    pub fold: bool,
    /// DSX_LOOP_PLAIN=1: training-free looping. The core repeats on its own output (no entry, no LoRA, the mixes run
    /// on as if layer core.1 - 1 were followed by core.0); the adapter's weights are loaded but zeroed
    pub plain: bool,
    /// what was loaded, for logs and cache keys: dir, passes and the options
    pub ident: String,
}

static LOOP: OnceLock<Option<Loop>> = OnceLock::new();

fn f32s(st: &SafeTensors, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let t = st.get(name)?;
    ensure!(t.dtype == "F32", "{name}: dtype {}", t.dtype);
    let v = st.bytes(t).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    Ok((v, t.shape.clone()))
}

fn layer_lora(st: &SafeTensors, l: usize, scale: f32) -> Result<LayerLora> {
    let p = |s: &str| (format!("blocks.{l}.{s}.lora_a"), format!("blocks.{l}.{s}.lora_b"));
    let ld = |s: &str| {
        let (a, b) = p(s);
        Lora::load(st, &a, &b)
    };
    Ok(LayerLora {
        wq_a: ld("attn.linears.wq_a")?,
        wkv: ld("attn.linears.wkv")?,
        wq_b: ld("attn.linears.wq_b")?,
        wo_a: (0..8).map(|g| ld(&format!("attn.linears.wo_a.g{g}"))).collect::<Result<_>>()?,
        wo_b: ld("attn.linears.wo_b")?,
        w1: ld("ffn.shared_experts.w1")?,
        w3: ld("ffn.shared_experts.w3")?,
        w2: ld("ffn.shared_experts.w2")?,
        scale,
    })
}

fn rms(x: &[f32]) -> f32 {
    (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + ENTRY_EPS).sqrt()
}

impl Loop {
    pub fn load(dir: &Path, passes: usize, anchor_only: bool, zero: bool, cd_omega: f32, fold: bool) -> Result<Loop> {
        ensure!(!fold || cd_omega == 0.0, "DSX_LOOP_FOLD and LoopCD: LoopCD needs the pass before the last");
        // a folded loop drops pass 0, whose output only the state half of the entry reads
        let anchor_only = anchor_only || fold;
        let plain = std::env::var("DSX_LOOP_PLAIN").is_ok_and(|v| v == "1");
        ensure!(!(plain && (fold || cd_omega != 0.0)), "DSX_LOOP_PLAIN with DSX_LOOP_FOLD or LoopCD");
        let zero = zero || plain;
        // DSX_LOOP_ABLATE=core,coda,entry: switch parts of the adapter off (attribution experiments)
        let ablate = std::env::var("DSX_LOOP_ABLATE").unwrap_or_default();
        let off = |part: &str| ablate.split(',').any(|p| p.trim() == part);
        ensure!(ablate.split(',').map(str::trim).all(|p| p.is_empty() || ["core", "coda", "entry"].contains(&p)), "DSX_LOOP_ABLATE={ablate}: parts are core, coda, entry");
        let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("loop.json")).context("loop.json")?)?;
        let core = (meta["core"][0].as_u64().context("core")? as usize, meta["core"][1].as_u64().context("core")? as usize);
        let trained_passes = meta["passes"].as_u64().context("passes")? as usize;
        let scale = meta["lora_scale"].as_f64().context("lora_scale")? as f32;
        let (hidden, hc) = (meta["hidden"].as_u64().unwrap_or(0) as usize, meta["hc_mult"].as_u64().unwrap_or(0) as usize);
        let est = SafeTensors::open_file(&dir.join("entry.safetensors"))?;
        let mut entries = vec![];
        for q in 1..trained_passes {
            let (gs, s) = f32s(&est, &format!("entry.p{q}.gs"))?;
            ensure!(s == [hc, hidden], "entry.p{q}.gs shape {s:?}");
            let (gm, _) = f32s(&est, &format!("entry.p{q}.gm"))?;
            let (mut a, sa) = f32s(&est, &format!("entry.p{q}.a"))?;
            let (b, _) = f32s(&est, &format!("entry.p{q}.b"))?;
            let rank = sa[1];
            let gs = if anchor_only {
                // anchor_only_loop: no gated copy of the state, and A's rows reading the state are zero
                a[..hidden * rank].iter_mut().for_each(|v| *v = 0.0);
                vec![0f32; gs.len()]
            } else {
                gs
            };
            let (gs, gm) = if zero || off("entry") { (vec![0f32; gs.len()], vec![0f32; gm.len()]) } else { (gs, gm) };
            entries.push(Entry { gs, gm, a, b, rank });
        }
        let cst = SafeTensors::open_file(&dir.join("core/adapter.safetensors"))?;
        let scale = if zero { 0.0 } else { scale };
        let core_lora = (core.0..core.1).map(|l| Ok((l, layer_lora(&cst, l, if off("core") { 0.0 } else { scale })?))).collect::<Result<_>>()?;
        let dst = SafeTensors::open_file(&dir.join("coda/adapter.safetensors"))?;
        let coda: Vec<usize> = meta["coda"].as_array().context("coda")?.iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let coda_lora = coda.iter().map(|&l| Ok((l, layer_lora(&dst, l, if off("coda") { 0.0 } else { scale })?))).collect::<Result<_>>()?;
        eprintln!(
            "loop adapter {}: layers {}..{} x {passes} passes (trained {trained_passes}), coda {coda:?}, LoRA scale {scale}{}{}",
            dir.display(),
            core.0,
            core.1,
            if fold { ", folded (anchor only, no stock pass)" } else if anchor_only { ", anchor only" } else if zero { ", ZEROED" } else { "" },
            if cd_omega != 0.0 { format!(", LoopCD {cd_omega}") } else { String::new() }
        );
        ensure!(passes >= 1, "loop passes: {passes}");
        let ident = format!("{} x{passes}{}{}{}{}{}{}", dir.display(), if plain { " plain" } else { "" }, if ablate.is_empty() { String::new() } else { format!(" ablate:{ablate}") }, if fold { " fold" } else { "" }, if anchor_only { " anchor-only" } else { "" }, if zero { " zero" } else { "" }, if cd_omega != 0.0 { format!(" cd{cd_omega}") } else { String::new() });
        Ok(Loop { core, passes, trained_passes, entries, core_lora, coda_lora, cd_omega, fold, plain, ident })
    }

    /// Set the process-wide loop (the `--loop` flag), before anything calls `get`. The DSX_LOOP_* options still apply.
    pub fn configure(dir: &Path, passes: usize) -> Result<&'static Loop> {
        let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        let cd = env("DSX_LOOP_CD").map(|v| v.parse()).transpose()?.unwrap_or(0.0);
        let anchor_only = env("DSX_LOOP_ANCHOR_ONLY").is_some_and(|v| v == "1");
        let zero = env("DSX_LOOP_ZERO").is_some_and(|v| v == "1");
        let fold = env("DSX_LOOP_FOLD").is_some_and(|v| v == "1");
        let l = Loop::load(dir, passes, anchor_only, zero, cd, fold)?;
        ensure!(LOOP.set(Some(l)).is_ok(), "the loop adapter was already set");
        Ok(LOOP.get().unwrap().as_ref().unwrap())
    }

    /// The layer visits of one token, (layer, pass): layers before the core once, the core `passes` times, then the
    /// coda (folded: passes 1.. only). Without a loop (or one pass) every layer once, in order.
    pub fn visits(lp: Option<&Loop>, n_layers: usize) -> Vec<(usize, usize)> {
        match lp.filter(|l| l.passes > 1) {
            None => (0..n_layers).map(|l| (l, 0)).collect(),
            Some(l) => (0..l.core.0)
                .map(|i| (i, 0))
                .chain((l.fold as usize..l.passes).flat_map(|p| (l.core.0..l.core.1).map(move |i| (i, p))))
                .chain((l.core.1..n_layers).map(|i| (i, 0)))
                .collect(),
        }
    }

    /// The process-wide loop from `--loop` (`configure`) or `DSX_LOOP*`, or None (the stock model).
    pub fn get() -> Option<&'static Loop> {
        LOOP.get_or_init(|| {
            let dir = std::env::var_os("DSX_LOOP").filter(|v| !v.is_empty())?;
            let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
            let passes = env("DSX_LOOP_PASSES").map(|v| v.parse().expect("DSX_LOOP_PASSES")).unwrap_or(2);
            let cd = env("DSX_LOOP_CD").map(|v| v.parse().expect("DSX_LOOP_CD")).unwrap_or(0.0);
            let anchor_only = env("DSX_LOOP_ANCHOR_ONLY").is_some_and(|v| v == "1");
            let zero = env("DSX_LOOP_ZERO").is_some_and(|v| v == "1");
            let fold = env("DSX_LOOP_FOLD").is_some_and(|v| v == "1");
            Some(Loop::load(Path::new(&dir), passes, anchor_only, zero, cd, fold).expect("DSX_LOOP adapter"))
        })
        .as_ref()
    }

    /// LoRA for layer `l` on pass `p`: core layers from pass 1 on, coda layers when the loop runs at all.
    pub fn lora(&self, l: usize, p: usize) -> Option<&LayerLora> {
        if self.passes < 2 {
            return None;
        }
        if (self.core.0..self.core.1).contains(&l) {
            if p >= 1 { self.core_lora.get(&l) } else { None }
        } else {
            self.coda_lora.get(&l)
        }
    }

    /// The entry weights of pass `p` >= 1 (passes past the trained count reuse the last trained entry)
    pub fn entry_for(&self, p: usize) -> &Entry {
        &self.entries[p.min(self.trained_passes - 1) - 1]
    }

    /// The workspace entry of pass `p` >= 1: per hyper-connection stream,
    /// `a + tanh(gs) (rms_match(norm s, a) - a) + gm ([norm s, norm a] A B)`, rounded once to bf16.
    pub fn entry(&self, p: usize, anchor: &[f32], s: &[f32], hc: usize, d: usize) -> Vec<f32> {
        let e = self.entry_for(p);
        let mut out = vec![0f32; hc * d];
        for k in 0..hc {
            let (a, sv) = (&anchor[k * d..(k + 1) * d], &s[k * d..(k + 1) * d]);
            let (ra, rs) = (rms(a), rms(sv));
            let ns: Vec<f32> = sv.iter().map(|v| v / rs).collect();
            let na: Vec<f32> = a.iter().map(|v| v / ra).collect();
            let k_hat = ra / rms(&ns);
            let mut z = vec![0f32; e.rank];
            for (i, &x) in ns.iter().chain(na.iter()).enumerate() {
                let row = &e.a[i * e.rank..(i + 1) * e.rank];
                for r in 0..e.rank {
                    z[r] += x * row[r];
                }
            }
            for j in 0..d {
                let delta: f32 = (0..e.rank).map(|r| z[r] * e.b[r * d + j]).sum();
                let s_hat = ns[j] * k_hat;
                let v = a[j] + e.gs[k * d + j].tanh() * (s_hat - a[j]) + e.gm[k * d + j] * delta;
                out[k * d + j] = round_bf16(v);
            }
        }
        out
    }

    /// LoopCD-Hidden: push the last pass's output away from the one before, RMS-matched per stream.
    pub fn loop_cd(&self, last: &[f32], prev: &[f32], hc: usize, d: usize) -> Vec<f32> {
        let w = self.cd_omega;
        let mut out = vec![0f32; hc * d];
        for k in 0..hc {
            let (m, r) = (&last[k * d..(k + 1) * d], &prev[k * d..(k + 1) * d]);
            let pushed: Vec<f32> = m.iter().zip(r).map(|(a, b)| a + w * (a - b)).collect();
            let f = rms(m) / rms(&pushed);
            for j in 0..d {
                out[k * d + j] = round_bf16(pushed[j] * f);
            }
        }
        out
    }
}
