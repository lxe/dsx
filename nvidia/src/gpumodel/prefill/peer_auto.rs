//! Per-pair startup policy. CUDA peer access can also be available over PCIe.
use super::{Gpu, IndexPeer, PeerEvents};
use anyhow::Result;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Off,
    Auto,
    On,
}

impl Mode {
    fn parse(value: Option<&str>) -> Self {
        match value {
            None | Some("auto") => Self::Auto,
            Some("1") => Self::On,
            _ => Self::Off,
        }
    }

    fn read(name: &str) -> Self {
        match std::env::var(name) {
            Ok(v) if matches!(v.as_str(), "auto" | "0" | "1") => Self::parse(Some(&v)),
            Err(std::env::VarError::NotPresent) => Self::parse(None),
            _ => {
                eprintln!("P2P: invalid {name}, disabling it");
                Self::Off
            }
        }
    }

    fn enabled(self, nvlink: bool) -> bool {
        self == Self::On || (self == Self::Auto && nvlink)
    }
}

// CUDA_VISIBLE_DEVICES can remap ordinals. Map UUIDs to the matrix labels,
// then find the actual column (the visible indices need not be contiguous).
fn topology(devices: &str, matrix: &str, a: &str, b: &str) -> Option<bool> {
    let label = |uuid: &str| {
        devices.lines().find_map(|line| {
            let (idx, id) = line.split_once(',')?;
            let idx = idx.trim().parse::<u32>().ok()?;
            (id.trim() == uuid).then(|| format!("GPU{idx}"))
        })
    };
    let (a, b) = (label(a)?, label(b)?);
    let mut lines = matrix.lines().filter(|l| !l.trim().is_empty());
    let header = lines.next()?.replace("\x1b[4m", "").replace("\x1b[0m", "");
    let col = header.split_whitespace().position(|v| v == b)?;
    let mut row = lines.find(|l| l.split_whitespace().next() == Some(a.as_str()))?.split_whitespace();
    let link = row.nth(col + 1)?;
    Some(link.strip_prefix("NV").and_then(|v| v.parse::<u32>().ok()).is_some_and(|v| v > 0))
}

fn nvlink(main: &Gpu, aux: &Gpu) -> Option<bool> {
    fn smi(args: &[&str]) -> Option<String> {
        let out = std::process::Command::new("nvidia-smi").args(args).output().ok()?;
        if !out.status.success() { return None; }
        String::from_utf8(out.stdout).ok()
    }
    topology(&smi(&["--query-gpu=index,uuid", "--format=csv,noheader"])?,
             &smi(&["topo", "-m"])?, &crate::gpu::uuid(main.ordinal), &crate::gpu::uuid(aux.ordinal))
}

/// Startup decision for one GPU pair. `DSX_P2P` and this probe gate every peer
/// path. Features read their own `auto`/`0`/`1` switch through [`PeerLink::allows`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct PeerLink {
    mode: Mode,
    /// NVLink confirmed by CUDA UUID and `nvidia-smi` topology. `None` when unknown.
    pub(crate) nvlink: Option<bool>,
}

impl PeerLink {
    /// `None` keeps host staging.
    pub(crate) fn probe(main: &Gpu, aux: &Gpu) -> Option<Self> {
        let mode = Mode::read("DSX_P2P");
        if mode == Mode::Off {
            eprintln!("P2P disabled, using host");
            return None;
        }
        if let Err(e) = main.probe_peer(aux, mode == Mode::Auto) {
            eprintln!("P2P GPU{} <-> GPU{} disabled, using host: {e}", main.ordinal, aux.ordinal);
            return None;
        }
        Some(Self { mode, nvlink: nvlink(main, aux) })
    }

    /// Unset or `auto` follows confirmed NVLink. `1` also allows other verified links.
    pub(crate) fn allows(&self, feature: &str) -> bool {
        Mode::read(feature).enabled(self.nvlink == Some(true))
    }
}

pub(super) fn setup(main: &Gpu, aux: &Gpu, can_balance: bool, can_index: bool) -> (Option<PeerEvents>, Option<IndexPeer>) {
    let Some(link) = PeerLink::probe(main, aux) else { return (None, None) };
    let balance = can_balance && link.allows("DSX_PREFILL_PEER_BALANCE");
    let events = (|| -> Result<PeerEvents> {
        Ok(PeerEvents {
            balance,
            sum_read: main.event()?,
            sum_ready: aux.event()?,
            indices_uploaded: aux.event()?,
        })
    })();
    let peer = match events {
        Ok(peer) => peer,
        Err(e) => {
            eprintln!("prefill P2P events unavailable, using host: {e}");
            return (None, None);
        }
    };
    let index = if can_index && link.allows("DSX_PREFILL_PEER_INDEXER") {
        aux.bind();
        let init = (|| -> Result<IndexPeer> {
            Ok(IndexPeer {
                topk: crate::topk::TopK::new(aux)?,
                score: aux.kernel("indexer_score")?,
                inputs_ready: main.event()?,
                index_ready: aux.event()?,
            })
        })();
        init.map_err(|e| eprintln!("prefill P2P indexer unavailable: {e}")).ok()
    } else { None };
    let fabric = match link.nvlink { Some(true) => "NVLink", Some(false) => "non-NVLink", None => "unknown" };
    eprintln!("prefill P2P GPU{} <-> GPU{} verified mode={:?} link={fabric} balance={balance} indexer/top-k={}",
              main.ordinal, aux.ordinal, link.mode, index.is_some());
    (Some(peer), index)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags() {
        for v in [None, Some("auto")] {
            assert_eq!(Mode::parse(v), Mode::Auto);
            assert!(Mode::parse(v).enabled(true));
            assert!(!Mode::parse(v).enabled(false));
        }
        for link in [true, false] {
            assert!(!Mode::parse(Some("0")).enabled(link));
            assert!(!Mode::parse(Some("invalid")).enabled(link));
            assert!(Mode::parse(Some("1")).enabled(link));
        }
    }

    #[test]
    fn remapped_devices() {
        let ids = "5, GPU-a\n2, GPU-b\n7, GPU-c";
        let matrix = "\t\x1b[4mGPU2 GPU5 GPU7 CPU Affinity\x1b[0m\nGPU2 X NV4 PHB\nGPU5 NV4 X SYS";
        assert_eq!(topology(ids, matrix, "GPU-a", "GPU-b"), Some(true));
        assert_eq!(topology(ids, matrix, "GPU-b", "GPU-a"), Some(true));
        assert_eq!(topology(ids, matrix, "GPU-b", "GPU-c"), Some(false));
        assert_eq!(topology(ids, matrix, "GPU-d", "GPU-a"), None);
        assert_eq!(topology(ids, "", "GPU-a", "GPU-b"), None);
    }
}
