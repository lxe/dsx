//! The engine abstraction and the single OS thread that runs it (GPU contexts are thread-bound).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc as std_mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
pub struct GenParams {
    pub max_new: usize,
    /// 0 = greedy
    pub temperature: f32,
    pub top_p: f32,
    pub seed: Option<u64>,
    /// EOS and friends. The worker enforces these and `max_new` too, so an engine may ignore them.
    pub stop_token_ids: Vec<u32>,
    /// logit penalty on hesitation tokens while the model is reasoning (None = off)
    pub hesitation: Option<Hesitation>,
    /// Fresh state per generation. Never stored with the prefix cache.
    pub thinking_budget: Option<ThinkingBudget>,
    /// images in the prompt, in order (their spans already expanded in the prompt ids)
    pub images: std::sync::Arc<Vec<crate::vision::ImageInput>>,
}

/// How `ThinkingBudget` closes an active thinking block when its token budget runs out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ThinkingClosureMode {
    Hard,
    Ramp,
    Inject,
    #[default]
    Soft,
}

impl ThinkingClosureMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hard => "hard",
            Self::Ramp => "ramp",
            Self::Inject => "inject",
            Self::Soft => "soft",
        }
    }
}

impl std::fmt::Display for ThinkingClosureMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for ThinkingClosureMode {
    type Err = &'static str;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "hard" => Ok(Self::Hard),
            "ramp" => Ok(Self::Ramp),
            "inject" => Ok(Self::Inject),
            "soft" => Ok(Self::Soft),
            _ => Err("expected one of: hard, ramp, inject, soft"),
        }
    }
}

/// Shared tokenizer-derived policy for soft-landing thinking budget closure.
#[derive(Clone, Debug)]
pub struct ThinkingClosePolicy {
    pub mode: ThinkingClosureMode,
    /// Logit bias added to `close` at the end of the ramp and throughout grace.
    pub max_bias: f32,
    pub ramp_frac: f32,
    pub grace_frac: f32,
    pub max_ramp_tokens: usize,
    pub max_grace_tokens: usize,
    /// Pre-tokenized wind-down phrase + `close`.
    pub wind_down: Arc<[u32]>,
    /// Pre-tokenized `"\n"` + `close`.
    pub hard_nl_close: Arc<[u32]>,
    /// Sorted, deduped vocab IDs ending in `\n\n` or `[.!?。！？]` + `\n`.
    pub strong_end_ids: Arc<[u32]>,
    /// Sorted, deduped vocab IDs ending in `\n`.
    pub ends_with_nl_ids: Arc<[u32]>,
    /// True if `wind_down[0]` is a pure-newline token so `start_drain` skips it when `last_tok` already ends in `\n`.
    pub wind_down_starts_nl: bool,
}

impl ThinkingClosePolicy {
    pub const DEFAULT_WIND_DOWN_TEXT: &str = "\n\nConsidering the limited time, I have to give the final answer now.\n";

    pub fn default_max_bias(mode: ThinkingClosureMode) -> f32 {
        match mode {
            ThinkingClosureMode::Ramp => 10.0,
            _ => 6.0,
        }
    }
}

fn sample_biased(sampler: &mut super::sample::Sampler, logits: &[f32], close: u32, bias: f32) -> u32 {
    if bias > 0.0 && bias.is_finite() {
        if let Some(&base) = logits.get(close as usize) {
            let mut biased = logits.to_vec();
            biased[close as usize] = base + bias;
            return sampler.sample(&biased);
        }
    }
    sampler.sample(logits)
}

/// Counts content tokens across all reasoning blocks in one assistant turn.
#[derive(Clone, Debug)]
pub struct ThinkingBudget {
    limit: usize,
    open: u32,
    close: u32,
    in_think: bool,
    think_tokens_used: usize,
    forced_closed: bool,
    policy: Option<Arc<ThinkingClosePolicy>>,
    grace_used: usize,
    last_tok: Option<u32>,
    draining: Option<(Arc<[u32]>, usize)>,
}

impl ThinkingBudget {
    pub fn new(limit: usize, enabled: bool, markers: Option<(u32, u32)>, prompt: &[u32]) -> Option<Self> {
        Self::new_with_policy(limit, enabled, markers, prompt, None)
    }

    pub fn new_with_policy(
        limit: usize,
        enabled: bool,
        markers: Option<(u32, u32)>,
        prompt: &[u32],
        policy: Option<Arc<ThinkingClosePolicy>>,
    ) -> Option<Self> {
        let (open, close) = markers?;
        (enabled && limit > 0).then_some(Self {
            limit,
            open,
            close,
            in_think: prompt.last() == Some(&open),
            think_tokens_used: 0,
            forced_closed: false,
            policy,
            grace_used: 0,
            last_tok: prompt.last().copied(),
            draining: None,
        })
    }

    /// True while emitting queued wind-down tokens before forcing `close`.
    pub fn is_draining(&self) -> bool {
        self.draining.is_some()
    }

    #[cfg(test)]
    pub(crate) fn state_snapshot(&self) -> (bool, usize, bool, usize) {
        (self.in_think, self.think_tokens_used, self.forced_closed, self.grace_used)
    }

    fn ramp_tokens(&self, policy: &ThinkingClosePolicy) -> usize {
        ((self.limit as f32 * policy.ramp_frac) as usize).min(policy.max_ramp_tokens).min(self.limit)
    }

    fn grace_tokens(&self, policy: &ThinkingClosePolicy) -> usize {
        ((self.limit as f32 * policy.grace_frac) as usize).min(policy.max_grace_tokens)
    }

    fn start_drain(&mut self, queue: Arc<[u32]>, skip_leading_nl: bool) -> u32 {
        let mut pos = 0;
        if skip_leading_nl
            && queue.len() > 1
            && self.last_tok.is_some_and(|t| {
                self.policy.as_ref().is_some_and(|p| p.ends_with_nl_ids.binary_search(&t).is_ok())
            })
        {
            pos = 1;
        }
        self.draining = Some((queue, pos));
        self.pop_drain()
    }

    fn pop_drain(&mut self) -> u32 {
        let (queue, pos) = self.draining.as_mut().expect("draining");
        let tok = queue.get(*pos).copied().unwrap_or(self.close);
        *pos += 1;
        self.last_tok = Some(tok);
        if *pos >= queue.len() {
            self.draining = None;
            self.in_think = false;
            self.forced_closed = true;
        }
        tok
    }

    /// Sample the next token while enforcing the thinking budget and soft-landing closure policy.
    pub fn sample(&mut self, sampler: &mut super::sample::Sampler, logits: &[f32]) -> u32 {
        // 1. Continue draining an active wind-down sequence without incrementing `think_tokens_used`.
        if self.draining.is_some() {
            return self.pop_drain();
        }
        // 2. After a forced close, never reopen a thinking block.
        if self.forced_closed {
            let mut masked = logits.to_vec();
            if let Some(l) = masked.get_mut(self.open as usize) {
                *l = f32::NEG_INFINITY;
            }
            let token = sampler.sample(&masked);
            // Even a degenerate distribution must not reopen the block.
            let token = if token == self.open { self.close } else { token };
            self.last_tok = Some(token);
            return token;
        }
        // 3. Outside a thinking block: sample normally and watch for reopening.
        if !self.in_think {
            let token = sampler.sample(logits);
            if token == self.open {
                self.in_think = true;
            }
            self.last_tok = Some(token);
            return token;
        }
        // 4. Inside a thinking block at or past budget: apply closure policy.
        if self.think_tokens_used >= self.limit {
            let Some(policy) = self.policy.clone() else {
                self.in_think = false;
                self.forced_closed = true;
                self.last_tok = Some(self.close);
                return self.close;
            };
            if matches!(policy.mode, ThinkingClosureMode::Hard) || self.limit < 64 {
                self.in_think = false;
                self.forced_closed = true;
                self.last_tok = Some(self.close);
                return self.close;
            }
            if matches!(policy.mode, ThinkingClosureMode::Inject) {
                return self.start_drain(policy.wind_down.clone(), policy.wind_down_starts_nl);
            }
            // Ramp | Soft
            let (queue, skip_nl) = match policy.mode {
                ThinkingClosureMode::Soft => (policy.wind_down.clone(), policy.wind_down_starts_nl),
                ThinkingClosureMode::Ramp => (policy.hard_nl_close.clone(), false),
                ThinkingClosureMode::Hard | ThinkingClosureMode::Inject => unreachable!(),
            };
            let grace_limit = self.grace_tokens(&policy);
            let at_strong_end = self.last_tok.is_some_and(|t| policy.strong_end_ids.binary_search(&t).is_ok());
            if self.grace_used >= grace_limit || at_strong_end {
                return self.start_drain(queue, skip_nl);
            }
            self.grace_used += 1;
            let token = sample_biased(sampler, logits, self.close, policy.max_bias);
            self.last_tok = Some(token);
            if token == self.close {
                // Natural close during grace: keep `forced_closed == false`.
                self.in_think = false;
            }
            return token;
        }
        // 5. Inside ramp window [limit - ramp_tokens, limit) for Ramp | Soft.
        if let Some(policy) = self.policy.as_ref() {
            if self.limit >= 64 && matches!(policy.mode, ThinkingClosureMode::Ramp | ThinkingClosureMode::Soft) {
                let ramp_tokens = self.ramp_tokens(policy);
                let ramp_start = self.limit - ramp_tokens;
                if ramp_tokens > 0 && self.think_tokens_used >= ramp_start {
                    let progress = ((self.think_tokens_used - ramp_start + 1) as f32 / ramp_tokens as f32).clamp(0.0, 1.0);
                    let token = sample_biased(sampler, logits, self.close, policy.max_bias * progress);
                    if token == self.open {
                        self.in_think = true;
                    } else if token == self.close {
                        self.in_think = false;
                    } else {
                        self.think_tokens_used += 1;
                    }
                    self.last_tok = Some(token);
                    return token;
                }
            }
        }
        // 6. Normal thinking before ramp (zero copy).
        let token = sampler.sample(logits);
        if token == self.open {
            self.in_think = true;
        } else if token == self.close {
            self.in_think = false;
        } else {
            self.think_tokens_used += 1;
        }
        self.last_tok = Some(token);
        token
    }
}

/// Subtract `lambda` from the logits of `ids` until `close` (`</think>`) is generated.
#[derive(Debug, Clone)]
pub struct Hesitation {
    pub lambda: f32,
    pub ids: std::sync::Arc<Vec<u32>>,
    pub close: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    Stop,
    Length,
    Cancelled,
}

/// What an engine knows about its last `generate` call. Unset timings fall back to the worker's wall clock
/// (prefill = until the first token, decode = the rest).
#[derive(Debug, Clone, Copy, Default)]
pub struct GenStats {
    pub prefill: Option<Duration>,
    pub decode: Option<Duration>,
    /// prompt tokens served from a KV/prefix cache
    pub cached_prompt_tokens: usize,
}

pub trait Engine: Send {
    /// Generate after `prompt`. Call `emit(token)` per generated token; stop early when it returns false.
    fn generate(&mut self, prompt: &[u32], p: &GenParams, emit: &mut dyn FnMut(u32) -> bool) -> Result<Finish>;
    /// `generate`, also reporting the prompt tokens a KV/prefix cache served: `cached(n)` at most once, before the
    /// first `emit`. The API's usage (`prompt_cache_hit_tokens`, `cached_tokens`, ...) waits for it. The default
    /// reports nothing (usage then says 0).
    fn generate_reporting(&mut self, prompt: &[u32], p: &GenParams, cached: &mut dyn FnMut(usize), emit: &mut dyn FnMut(u32) -> bool) -> Result<Finish> {
        let _ = cached;
        self.generate(prompt, p, emit)
    }
    /// Timings/cache stats of the last `generate` call.
    fn last_stats(&self) -> GenStats {
        GenStats::default()
    }
    /// Called on the engine thread while no job is queued: one short slice of background work (a few ms at most, so a
    /// new job waits no longer). Returns true when more work is waiting (the next slice follows at once).
    fn idle(&mut self) -> bool {
        false
    }
}

/// How long the engine thread waits for a job before giving `Engine::idle` a slice.
const IDLE_TICK: Duration = Duration::from_millis(200);

/// An engine that runs many sequences at once (continuous batching). The worker thread admits queued requests while
/// `has_room`, then calls `step` in a loop; each step advances every running sequence (prefill chunks and/or one
/// decoded token) and returns the tokens it produced. The worker enforces stop tokens, `max_new` and disconnects,
/// and calls `finish` when a sequence ends.
pub trait BatchEngine: Send {
    /// Can another sequence start now?
    fn has_room(&self) -> bool;
    /// Start sequence `id` after `prompt` (its prefill may run over the following steps).
    fn start(&mut self, id: u64, prompt: &[u32], p: &GenParams) -> Result<()>;
    /// Advance every running sequence by one step: (id, token) for each token produced.
    fn step(&mut self) -> Result<Vec<(u64, u32)>>;
    /// Sequence `id` is done (stop, length, cancelled or failed): free its slot.
    fn finish(&mut self, id: u64);
    /// Prompt tokens of sequence `id` served from a cache (for the log).
    fn cached_prompt_tokens(&self, _id: u64) -> usize {
        0
    }
}

/// Engine thread -> request handler.
#[derive(Debug)]
pub enum Event {
    /// The prompt is processed; `cached_prompt_tokens` of it came from a cache. Sent at most once, before any token.
    Prefilled { cached_prompt_tokens: usize },
    Token(u32),
    Done { finish: Finish },
    Error(String),
}

struct Job {
    id: String,
    prompt: Vec<u32>,
    params: GenParams,
    tx: mpsc::UnboundedSender<Event>,
    queued: Instant,
}

/// Cloneable handle to the engine thread: a FIFO of jobs, one at a time.
#[derive(Clone)]
pub struct EngineHandle {
    tx: std_mpsc::Sender<Job>,
    pending: Arc<AtomicUsize>,
}

impl EngineHandle {
    /// Construct the engine on a dedicated thread (`make` runs there) and start serving jobs.
    pub fn spawn(make: impl FnOnce() -> Result<Box<dyn Engine>> + Send + 'static) -> Result<Self> {
        let (tx, rx) = std_mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = std_mpsc::channel::<Result<()>>();
        let pending = Arc::new(AtomicUsize::new(0));
        let pend = pending.clone();
        std::thread::Builder::new()
            .name("dsx-engine".into())
            .spawn(move || {
                let mut engine = match make() {
                    Ok(e) => {
                        let _ = ready_tx.send(Ok(()));
                        e
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let mut more = false;
                loop {
                    match rx.recv_timeout(if more { Duration::from_millis(1) } else { IDLE_TICK }) {
                        Ok(job) => {
                            run_job(engine.as_mut(), job);
                            pend.fetch_sub(1, Ordering::SeqCst);
                            more = false;
                        }
                        Err(std_mpsc::RecvTimeoutError::Timeout) => more = engine.idle(),
                        Err(std_mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
            })?;
        ready_rx.recv().context("engine thread died during construction")??;
        Ok(Self { tx, pending })
    }

    /// Construct a batched engine on a dedicated thread and serve jobs concurrently (continuous batching).
    pub fn spawn_batch(make: impl FnOnce() -> Result<Box<dyn BatchEngine>> + Send + 'static) -> Result<Self> {
        let (tx, rx) = std_mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = std_mpsc::channel::<Result<()>>();
        let pending = Arc::new(AtomicUsize::new(0));
        let pend = pending.clone();
        std::thread::Builder::new()
            .name("dsx-engine".into())
            .spawn(move || {
                let engine = match make() {
                    Ok(e) => {
                        let _ = ready_tx.send(Ok(()));
                        e
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                run_batch(engine, rx, pend);
            })?;
        ready_rx.recv().context("engine thread died during construction")??;
        Ok(Self { tx, pending })
    }

    /// Queue a generation; tokens and the final event arrive on the returned channel.
    /// Dropping the receiver cancels the job (queued or running).
    pub fn submit(&self, id: String, prompt: Vec<u32>, params: GenParams) -> Result<mpsc::UnboundedReceiver<Event>> {
        let (tx, rx) = mpsc::unbounded_channel();
        let ahead = self.pending.fetch_add(1, Ordering::SeqCst);
        tracing::info!(%id, prompt_tokens = prompt.len(), max_new = params.max_new, queue_position = ahead, "queued");
        let job = Job { id, prompt, params, tx, queued: Instant::now() };
        if self.tx.send(job).is_err() {
            self.pending.fetch_sub(1, Ordering::SeqCst);
            anyhow::bail!("engine thread is gone");
        }
        Ok(rx)
    }

    /// Jobs queued or running.
    pub fn pending(&self) -> usize {
        self.pending.load(Ordering::SeqCst)
    }
}

fn run_job(engine: &mut dyn Engine, job: Job) {
    let Job { id, prompt, params, tx, queued } = job;
    if tx.is_closed() {
        tracing::info!(%id, "cancelled while queued");
        return;
    }
    let wait = queued.elapsed();
    let t0 = Instant::now();
    let mut first: Option<Instant> = None;
    let mut generated = 0usize;
    let (mut hit_stop, mut hit_len, mut gone) = (false, false, false);
    let ptx = tx.clone();
    let mut cached = |n: usize| {
        let _ = ptx.send(Event::Prefilled { cached_prompt_tokens: n });
    };
    let r = {
        let mut emit = |tok: u32| -> bool {
            if hit_stop || hit_len || gone {
                return false;
            }
            first.get_or_insert_with(Instant::now);
            if params.stop_token_ids.contains(&tok) {
                hit_stop = true;
                return false;
            }
            generated += 1;
            if tx.send(Event::Token(tok)).is_err() {
                gone = true;
                return false;
            }
            if generated >= params.max_new {
                hit_len = true;
                return false;
            }
            true
        };
        if params.max_new == 0 { Ok(Finish::Length) } else { engine.generate_reporting(&prompt, &params, &mut cached, &mut emit) }
    };
    let total = t0.elapsed();
    let st = engine.last_stats();
    let ttft = first.map(|f| f - t0).unwrap_or(total);
    let prefill = st.prefill.unwrap_or(ttft);
    let decode = st.decode.unwrap_or(total.saturating_sub(ttft));
    let finish = match r {
        Ok(f) => {
            // the worker's own stop/length/disconnect checks win over what the engine says
            let f = if hit_stop { Finish::Stop } else if hit_len { Finish::Length } else if gone { Finish::Cancelled } else { f };
            let _ = tx.send(Event::Done { finish: f });
            format!("{f:?}")
        }
        Err(e) => {
            tracing::error!(%id, "engine error: {e:#}");
            let _ = tx.send(Event::Error(format!("{e:#}")));
            "Error".into()
        }
    };
    let decode_tps = if generated > 1 { (generated - 1) as f64 / decode.as_secs_f64().max(1e-9) } else { 0.0 };
    tracing::info!(
        %id,
        prompt_tokens = prompt.len(),
        cached_prompt_tokens = st.cached_prompt_tokens,
        generated,
        queue_ms = wait.as_millis() as u64,
        prefill_ms = prefill.as_millis() as u64,
        decode_ms = decode.as_millis() as u64,
        prefill_tps = format!("{:.1}", (prompt.len() - st.cached_prompt_tokens.min(prompt.len())) as f64 / prefill.as_secs_f64().max(1e-9)),
        decode_tps = format!("{decode_tps:.2}"),
        finish,
        "done"
    );
}

struct Running {
    job_id: String,
    prompt_tokens: usize,
    params: GenParams,
    tx: mpsc::UnboundedSender<Event>,
    queued: Instant,
    started: Instant,
    first: Option<Instant>,
    generated: usize,
}

/// The batched engine thread: admit, step, route tokens, end sequences.
fn run_batch(mut engine: Box<dyn BatchEngine>, rx: std_mpsc::Receiver<Job>, pend: Arc<AtomicUsize>) {
    let mut queue: std::collections::VecDeque<Job> = Default::default();
    let mut running: std::collections::HashMap<u64, Running> = Default::default();
    let mut next_id = 1u64;
    let mut done = |engine: &mut dyn BatchEngine, running: &mut std::collections::HashMap<u64, Running>, id: u64, f: Option<Finish>, err: Option<String>| {
        engine.finish(id);
        pend.fetch_sub(1, Ordering::SeqCst);
        if let Some(r) = running.remove(&id) {
            let total = r.started.elapsed();
            let ttft = r.first.map(|t| t - r.started).unwrap_or(total);
            let fin = match (&f, &err) {
                (_, Some(e)) => {
                    let _ = r.tx.send(Event::Error(e.clone()));
                    "Error".to_string()
                }
                (Some(f), None) => {
                    let _ = r.tx.send(Event::Done { finish: *f });
                    format!("{f:?}")
                }
                _ => "?".into(),
            };
            let decode = total.saturating_sub(ttft);
            let tps = if r.generated > 1 { (r.generated - 1) as f64 / decode.as_secs_f64().max(1e-9) } else { 0.0 };
            tracing::info!(id = %r.job_id, prompt_tokens = r.prompt_tokens, cached_prompt_tokens = engine.cached_prompt_tokens(id), generated = r.generated,
                queue_ms = (r.started - r.queued).as_millis() as u64, prefill_ms = ttft.as_millis() as u64, decode_ms = decode.as_millis() as u64,
                decode_tps = format!("{tps:.2}"), finish = fin, running = running.len(), "done");
        }
    };
    loop {
        // intake: block when there is nothing to do
        if running.is_empty() && queue.is_empty() {
            match rx.recv() {
                Ok(j) => queue.push_back(j),
                Err(_) => return,
            }
        }
        while let Ok(j) = rx.try_recv() {
            queue.push_back(j);
        }
        // admit
        while engine.has_room() {
            let Some(j) = queue.pop_front() else { break };
            if j.tx.is_closed() {
                tracing::info!(id = %j.id, "cancelled while queued");
                pend.fetch_sub(1, Ordering::SeqCst);
                continue;
            }
            if j.params.max_new == 0 {
                let _ = j.tx.send(Event::Done { finish: Finish::Length });
                pend.fetch_sub(1, Ordering::SeqCst);
                continue;
            }
            let id = next_id;
            next_id += 1;
            let r = Running { job_id: j.id.clone(), prompt_tokens: j.prompt.len(), params: j.params.clone(), tx: j.tx, queued: j.queued, started: Instant::now(), first: None, generated: 0 };
            running.insert(id, r);
            if let Err(e) = engine.start(id, &j.prompt, &j.params) {
                tracing::error!(id = %j.id, "start failed: {e:#}");
                done(engine.as_mut(), &mut running, id, None, Some(format!("{e:#}")));
            }
        }
        if running.is_empty() {
            continue;
        }
        // disconnects
        let gone: Vec<u64> = running.iter().filter(|(_, r)| r.tx.is_closed()).map(|(&id, _)| id).collect();
        for id in gone {
            done(engine.as_mut(), &mut running, id, Some(Finish::Cancelled), None);
        }
        if running.is_empty() {
            continue;
        }
        match engine.step() {
            Ok(out) => {
                for (id, tok) in out {
                    let Some(r) = running.get_mut(&id) else { continue };
                    if r.first.is_none() {
                        let _ = r.tx.send(Event::Prefilled { cached_prompt_tokens: engine.cached_prompt_tokens(id) });
                    }
                    r.first.get_or_insert_with(Instant::now);
                    if r.params.stop_token_ids.contains(&tok) {
                        done(engine.as_mut(), &mut running, id, Some(Finish::Stop), None);
                        continue;
                    }
                    r.generated += 1;
                    if r.tx.send(Event::Token(tok)).is_err() {
                        done(engine.as_mut(), &mut running, id, Some(Finish::Cancelled), None);
                        continue;
                    }
                    if r.generated >= r.params.max_new {
                        done(engine.as_mut(), &mut running, id, Some(Finish::Length), None);
                    }
                }
            }
            Err(e) => {
                tracing::error!("engine step failed: {e:#}");
                let ids: Vec<u64> = running.keys().copied().collect();
                for id in ids {
                    done(engine.as_mut(), &mut running, id, None, Some(format!("{e:#}")));
                }
            }
        }
    }
}

static REQ: AtomicU64 = AtomicU64::new(0);

/// Unique-enough request id: prefix + unix seconds + counter.
pub fn request_id(prefix: &str) -> String {
    let n = REQ.fetch_add(1, Ordering::Relaxed);
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    format!("{prefix}{t:x}{n:04x}")
}
