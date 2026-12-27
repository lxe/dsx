//! Pure state machine for maintaining a desktop-VRAM reserve alongside dynamically sized expert stores, plus
//! shared opt-out environment parsing used by host-buffer controls (`gpu.rs`). Zero CUDA dependency.

use std::time::{Duration, Instant};

/// Default poll interval for the dynamic desktop-VRAM buffer maintainer (`DSX_VRAM_GUARD_MS`).
pub const VRAM_GUARD_DEFAULT_POLL: Duration = Duration::from_millis(500);
/// Default sustained headroom cooldown before reclaiming a piece (`DSX_VRAM_GUARD_RECLAIM_S`).
pub const VRAM_GUARD_DEFAULT_RECLAIM: Duration = Duration::from_secs(5);
/// Minimum extra headroom above `reserve + piece` required before reclaiming a piece (256 MiB).
/// For a 256 MiB piece this requires `reserve + 512 MiB` free continuously for the cooldown.
pub const VRAM_GUARD_DEADBAND_BYTES: usize = 256 << 20;

/// Opt-out boolean env var parser: default enabled; `"0"`, `"false"`, `"off"` (trimmed, ASCII case-insensitive) disable.
pub fn parse_opt_out_env(raw: Option<&str>) -> bool {
    let Some(v) = raw else { return true };
    let v = v.trim();
    if v.is_empty() {
        return true;
    }
    !matches!(v.to_ascii_lowercase().as_str(), "0" | "false" | "off")
}

/// True when reclaiming one `piece` keeps free VRAM at or above `reserve + margin` and no waiters are blocked.
pub fn can_take_back(free: usize, reserve: usize, margin: usize, piece: usize, backed: usize, total: usize, waiting: bool) -> bool {
    !waiting && backed < total && free >= reserve.saturating_add(piece).saturating_add(margin)
}

/// Settings for the dynamic desktop-VRAM buffer maintainer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramGuardCfg {
    pub enabled: bool,
    pub poll_interval: Duration,
    pub reclaim_cooldown: Duration,
    pub reclaim_deadband: usize,
}

impl Default for VramGuardCfg {
    fn default() -> Self {
        Self {
            enabled: true,
            poll_interval: VRAM_GUARD_DEFAULT_POLL,
            reclaim_cooldown: VRAM_GUARD_DEFAULT_RECLAIM,
            reclaim_deadband: VRAM_GUARD_DEADBAND_BYTES,
        }
    }
}

impl VramGuardCfg {
    /// Parse `DSX_VRAM_GUARD`, `DSX_VRAM_GUARD_MS`, and `DSX_VRAM_GUARD_RECLAIM_S`.
    pub fn from_raw(enabled: Option<&str>, poll_ms: Option<&str>, reclaim_s: Option<&str>) -> Self {
        let enabled = parse_opt_out_env(enabled);
        let poll_interval = poll_ms
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&ms| ms > 0)
            .map(Duration::from_millis)
            .unwrap_or(VRAM_GUARD_DEFAULT_POLL);
        let reclaim_cooldown = reclaim_s
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(Duration::from_secs)
            .unwrap_or(VRAM_GUARD_DEFAULT_RECLAIM);
        Self { enabled, poll_interval, reclaim_cooldown, reclaim_deadband: VRAM_GUARD_DEADBAND_BYTES }
    }

    pub fn from_env() -> Self {
        Self::from_raw(
            std::env::var("DSX_VRAM_GUARD").ok().as_deref(),
            std::env::var("DSX_VRAM_GUARD_MS").ok().as_deref(),
            std::env::var("DSX_VRAM_GUARD_RECLAIM_S").ok().as_deref(),
        )
    }
}

/// Action returned by `VramGuard::evaluate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardAction {
    None,
    /// `free < reserve` and `backed > floor`: give piece(s) back to CUDA until `free >= reserve` or `backed <= floor`.
    Give,
    /// `free < reserve` and `backed <= floor`: clamped at `floor_pieces`.
    /// `entered_floor` is true only on the transition into the clamped state (prevents log spam).
    AtFloor { entered_floor: bool },
    /// Sustained headroom `>= reserve + piece + max(margin, deadband)` persisted for `reclaim_cooldown`: reclaim one piece.
    Take,
}

/// State machine maintaining a VRAM reserve when external desktop processes (browsers, compositors, capture apps)
/// allocate or free VRAM while `dsx` is running or idle.
///
/// `floor_pieces` policy: under external VRAM pressure, the guard never gives expert-store pieces below `floor_pieces`
/// and emits at most one warning on entering the clamped state until VRAM recovers above `reserve`.
#[derive(Debug)]
pub struct VramGuard {
    cfg: VramGuardCfg,
    last_check: Option<Instant>,
    headroom_since: Option<Instant>,
    at_floor: bool,
}

impl VramGuard {
    pub fn new(cfg: VramGuardCfg) -> Self {
        Self { cfg, last_check: None, headroom_since: None, at_floor: false }
    }

    pub fn from_env() -> Self {
        Self::new(VramGuardCfg::from_env())
    }

    pub fn cfg(&self) -> VramGuardCfg {
        self.cfg
    }

    pub fn is_enabled(&self) -> bool {
        self.cfg.enabled
    }

    /// True when enabled and at least `poll_interval` has elapsed since the last check.
    pub fn should_poll(&self, now: Instant) -> bool {
        self.cfg.enabled && self.last_check.is_none_or(|t| now.saturating_duration_since(t) >= self.cfg.poll_interval)
    }

    /// Record that a shrink loop hit `floor_pieces` while `free` remained below `reserve`.
    /// Returns `true` only on the first transition into the clamped state.
    pub fn mark_at_floor(&mut self) -> bool {
        let entered = !self.at_floor;
        self.at_floor = true;
        entered
    }

    /// Evaluate current VRAM headroom and decide whether to shrink, clamp at floor, reclaim one piece, or wait.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate(
        &mut self,
        now: Instant,
        free: usize,
        reserve: usize,
        margin: usize,
        piece: usize,
        backed: usize,
        total: usize,
        floor: usize,
        waiting: bool,
        refill_paused: bool,
    ) -> GuardAction {
        if !self.cfg.enabled {
            return GuardAction::None;
        }
        self.last_check = Some(now);
        if free < reserve {
            self.headroom_since = None;
            if backed > floor {
                self.at_floor = false;
                return GuardAction::Give;
            }
            return GuardAction::AtFloor { entered_floor: self.mark_at_floor() };
        }
        self.at_floor = false;
        if backed >= total || waiting || refill_paused {
            self.headroom_since = None;
            return GuardAction::None;
        }
        let deadband = margin.max(self.cfg.reclaim_deadband);
        if !can_take_back(free, reserve, deadband, piece, backed, total, waiting) {
            self.headroom_since = None;
            return GuardAction::None;
        }
        let since = *self.headroom_since.get_or_insert(now);
        if now.saturating_duration_since(since) >= self.cfg.reclaim_cooldown {
            // Require a full cooldown again before taking the next piece (smooth reclaim, at most 1 per tick).
            self.headroom_since = Some(now);
            return GuardAction::Take;
        }
        GuardAction::None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;
    const PIECE: usize = 256 * MIB;
    const RES: usize = 1024 * MIB;

    #[test]
    fn vram_guard_env_parsing_and_disable() {
        assert_eq!(VramGuardCfg::from_raw(None, None, None), VramGuardCfg::default());
        for off in ["0", "false", "FALSE", " off ", "Off"] {
            assert!(!parse_opt_out_env(Some(off)), "{off}");
            let mut g = VramGuard::new(VramGuardCfg::from_raw(Some(off), None, None));
            let t = Instant::now();
            assert!(!g.is_enabled());
            assert!(!g.should_poll(t));
            assert_eq!(g.evaluate(t, 0, RES, 28 * MIB, PIECE, 20, 30, 5, false, false), GuardAction::None);
        }
        for on in ["", "1", "true", "on", "yes"] {
            assert!(parse_opt_out_env(Some(on)), "{on}");
        }
        let custom = VramGuardCfg::from_raw(Some("1"), Some("250"), Some("8"));
        assert!(custom.enabled);
        assert_eq!(custom.poll_interval, Duration::from_millis(250));
        assert_eq!(custom.reclaim_cooldown, Duration::from_secs(8));
        assert_eq!(custom.reclaim_deadband, 256 * MIB);
        // Invalid / zero poll falls back to default 500 ms; invalid reclaim falls back to 5 s; 0 s reclaim allowed.
        let fallback = VramGuardCfg::from_raw(None, Some("0"), Some("abc"));
        assert_eq!(fallback.poll_interval, Duration::from_millis(500));
        assert_eq!(fallback.reclaim_cooldown, Duration::from_secs(5));
        assert_eq!(VramGuardCfg::from_raw(None, Some("bad"), Some("0")).reclaim_cooldown, Duration::ZERO);
    }

    #[test]
    fn vram_guard_external_app_consumes_1gib_gives_4_pieces() {
        let mut g = VramGuard::new(VramGuardCfg::default());
        let t0 = Instant::now();
        let (mut free, mut backed, total, floor, margin) = (RES - 1024 * MIB, 30usize, 30usize, 10usize, 28 * MIB);
        assert!(g.should_poll(t0));
        assert_eq!(g.evaluate(t0, free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::Give);
        // Simulate caller giving pieces in one tick until free >= reserve or floor reached.
        let mut given = 0;
        while free < RES && backed > floor {
            backed -= 1;
            free += PIECE;
            given += 1;
        }
        assert_eq!(given, 4);
        assert_eq!(backed, 26);
        assert_eq!(free, RES);
        // Rate limited until poll_interval elapses.
        assert!(!g.should_poll(t0 + Duration::from_millis(499)));
        assert!(g.should_poll(t0 + Duration::from_millis(500)));
        assert_eq!(g.evaluate(t0 + Duration::from_millis(500), free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
    }

    #[test]
    fn vram_guard_external_app_frees_1gib_waits_for_deadband_and_cooldown_then_reclaims_smoothly() {
        let mut g = VramGuard::new(VramGuardCfg::default());
        let t0 = Instant::now();
        let (total, floor, margin) = (30usize, 10usize, 28 * MIB);
        let mut backed = 26usize;
        // reserve (1024) + piece (256) + deadband (256) = 1536 MiB required.
        let mut free = RES + 1024 * MIB;
        let threshold = RES + PIECE + VRAM_GUARD_DEADBAND_BYTES;
        assert_eq!(threshold, 1536 * MIB);

        assert_eq!(g.evaluate(t0, free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
        for step in 1..10 {
            let t = t0 + Duration::from_millis(step * 500);
            assert_eq!(g.evaluate(t, free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
        }
        let t1 = t0 + Duration::from_secs(5);
        assert_eq!(g.evaluate(t1, free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::Take);
        backed += 1;
        free -= PIECE;

        assert_eq!(g.evaluate(t1 + Duration::from_millis(500), free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
        assert_eq!(g.evaluate(t1 + Duration::from_millis(4500), free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
        let t2 = t1 + Duration::from_secs(5);
        assert_eq!(g.evaluate(t2, free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::Take);
        backed += 1;
        free -= PIECE;

        let t3 = t2 + Duration::from_secs(5);
        assert_eq!(g.evaluate(t3, free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::Take);
        backed += 1;
        free -= PIECE;
        assert_eq!((backed, free), (29, RES + 256 * MIB));

        assert_eq!(g.evaluate(t3 + Duration::from_secs(5), free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
        assert_eq!(g.evaluate(t3 + Duration::from_secs(30), free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
        assert_eq!(backed, 29);

        assert_eq!(g.evaluate(t3 + Duration::from_secs(31), RES + 1024 * MIB, RES, margin, PIECE, backed, total, floor, true, false), GuardAction::None);
        assert_eq!(g.evaluate(t3 + Duration::from_secs(32), RES + 1024 * MIB, RES, margin, PIECE, backed, total, floor, false, true), GuardAction::None);
        assert_eq!(g.evaluate(t3 + Duration::from_secs(33), RES + 1024 * MIB, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
    }

    #[test]
    fn vram_guard_oscillating_desktop_vram_has_zero_thrashing() {
        let mut g = VramGuard::new(VramGuardCfg::default());
        let t0 = Instant::now();
        let (backed, total, floor, margin) = (26usize, 30usize, 10usize, 28 * MIB);
        for i in 0..40 {
            let t = t0 + Duration::from_millis(i * 500);
            let free = if i % 2 == 0 { RES } else { RES + 512 * MIB - 1 };
            assert_eq!(g.evaluate(t, free, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None, "tick {i}");
        }
        for cycle in 0..6u64 {
            let base = t0 + Duration::from_secs(20 + cycle * 4);
            assert_eq!(g.evaluate(base, RES + 600 * MIB, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
            assert_eq!(g.evaluate(base + Duration::from_secs(2), RES + 600 * MIB, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
            assert_eq!(g.evaluate(base + Duration::from_secs(3), RES + 400 * MIB, RES, margin, PIECE, backed, total, floor, false, false), GuardAction::None);
        }
    }

    #[test]
    fn vram_guard_clamps_at_floor_without_panic_or_log_spam() {
        let mut g = VramGuard::new(VramGuardCfg::default());
        let t0 = Instant::now();
        let (total, floor, margin) = (30usize, 10usize, 28 * MIB);
        assert_eq!(
            g.evaluate(t0, RES - 512 * MIB, RES, margin, PIECE, floor, total, floor, false, false),
            GuardAction::AtFloor { entered_floor: true }
        );
        for step in 1..10 {
            assert_eq!(
                g.evaluate(t0 + Duration::from_millis(step * 500), RES - 512 * MIB, RES, margin, PIECE, floor, total, floor, false, false),
                GuardAction::AtFloor { entered_floor: false }
            );
        }
        assert_eq!(
            g.evaluate(t0 + Duration::from_secs(10), RES - 512 * MIB, RES, margin, PIECE, floor - 2, total, floor, false, false),
            GuardAction::AtFloor { entered_floor: false }
        );
        assert_eq!(g.evaluate(t0 + Duration::from_secs(11), RES, RES, margin, PIECE, floor, total, floor, false, false), GuardAction::None);
        assert_eq!(
            g.evaluate(t0 + Duration::from_secs(12), RES - 1, RES, margin, PIECE, floor, total, floor, false, false),
            GuardAction::AtFloor { entered_floor: true }
        );
    }
}
