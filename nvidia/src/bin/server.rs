//! dsx-server: OpenAI / Anthropic compatible HTTP API for the dsx engine.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Result, anyhow};
use clap::Parser;
use dsx::server::mock::{MockEngine, MockMode};
use dsx::server::{AppState, EngineHandle, ServerConfig};
use tokenizers::Tokenizer;

#[derive(Parser)]
#[command(about = "OpenAI / Anthropic compatible API server for DeepSeek-V4.1-Flash (dsx)")]
struct Cli {
    /// DeepSeek V4.1 tokenizer.json; default: the one stored in the model GGUF (`dsx.tokenizer_json`)
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8090)]
    port: u16,
    /// model id reported by /v1/models
    #[arg(long, default_value = "deepseek-v4.1-flash")]
    model_name: String,
    /// context window (prompt + generated tokens)
    #[arg(long, default_value_t = 32768)]
    ctx: usize,
    /// generation cap when a request sets no max_tokens
    #[arg(long, default_value_t = 8192)]
    max_tokens: usize,
    /// default sampling when a request sets none
    #[arg(long, default_value_t = 1.0)]
    temperature: f32,
    #[arg(long, default_value_t = 1.0)]
    top_p: f32,
    /// logit penalty on hesitation tokens ("Wait", "But", "Alternatively", ...) while reasoning; 0 = off.
    /// A request's `hesitation_penalty` field overrides it.
    #[arg(long, default_value_t = 0.0)]
    hesitation_penalty: f32,
    /// Effort when omitted by the client (1..=100, low, medium, high, max or none)
    #[arg(long, env = "DSX_REASONING_EFFORT_DEFAULT")]
    reasoning_effort_default: Option<dsx::server::EffortDefault>,
    /// Total reasoning tokens per turn across all thinking blocks (0 = unlimited)
    #[arg(long, env = "DSX_THINKING_BUDGET", default_value_t = 0)]
    thinking_budget: usize,
    /// How to close an active thinking block when thinking_budget is reached (hard, ramp, inject, soft)
    #[arg(long, env = "DSX_THINKING_BUDGET_CLOSURE", default_value = "soft")]
    thinking_budget_closure: dsx::server::engine::ThinkingClosureMode,
    /// add CPU expert outputs ranked R or lower (0 = best of 6) one layer late; changes model numerics.
    /// T16 decode eval measured KL ~0.208 without deferral vs ~0.237 at R=3; speed depends on workload.
    /// Off unless set here or through DSX_DEFER=R.
    #[arg(long)]
    defer_rank: Option<usize>,
    /// checkpoint directory with DSpark's `mtp.*` shards (`dsx fetch-mtp DIR` downloads only those): speculative
    /// decoding, off unless given. Drafts only while the answer repeats its prompt or itself, and only while that
    /// measures faster; its stack (several GB, DSX_DSPARK_SLOTS) is set aside before the experts are placed, on an aux GPU with room for it
    /// or else the main GPU. See docs/dspark.md.
    #[arg(long)]
    dspark: Option<std::path::PathBuf>,
    /// run the deterministic mock engine instead of the model
    #[arg(long)]
    mock: bool,
    /// mock: repeat the prompt tokens instead of the scripted replies
    #[arg(long)]
    mock_echo: bool,
    /// mock: sleep per generated token
    #[arg(long, default_value_t = 0)]
    mock_delay_ms: u64,
    /// require this key on every API request (`Authorization: Bearer <key>` or `x-api-key: <key>`);
    /// `openssl rand -hex 32` makes one. Health checks and the web UI's files stay open.
    #[arg(long, env = "DSX_API_KEY")]
    api_key: Option<String>,
    /// model: GGUF export or HF checkpoint dir
    #[arg(long)]
    model: Option<PathBuf>,
    #[arg(long)]
    engram: Option<PathBuf>,
    /// a GGUF of replacement tensors laid over the model's, e.g. an abliterated build's few edited matrices
    #[arg(long, env = "DSX_OVERLAY")]
    overlay: Option<PathBuf>,
    #[arg(long, default_value_t = 4096)]
    chunk: usize,
    /// GB of routed experts on the main GPU (picked by host-link bandwidth); negative = its free memory minus that
    #[arg(long = "main-gb", alias = "gpu0-gb", value_name = "GB", default_value_t = -1.5, allow_negative_numbers = true)]
    gpu0_gb: f64,
    /// GB of routed experts on each other GPU; negative = its free memory minus that; 0 = main GPU only
    #[arg(long = "aux-gb", alias = "gpu1-gb", value_name = "GB", default_value_t = -1.0, allow_negative_numbers = true)]
    gpu1_gb: f64,
    #[arg(long, default_value_t = 0.0)]
    arena_gb: f64,
    /// expert hotness ranking (rank.json from calibration)
    #[arg(long)]
    rank: Option<std::path::PathBuf>,
    /// vision weights (`vision.safetensors`, or the official checkpoint directory): enables image input.
    /// Default: `vision.safetensors` next to the model, when present.
    #[arg(long)]
    vision: Option<std::path::PathBuf>,
    /// text only: don't load the vision weights even if `vision.safetensors` sits next to the model
    #[arg(long)]
    no_vision: bool,
    /// most LLM tokens one image may cost; larger images are scaled down to fit. 1024 is DeepSeek's
    /// `vision_max_n_token`; more keeps finer detail on big images but goes beyond what the model was tuned on
    #[arg(long, env = "DSX_VISION_MAX_TOKENS", default_value_t = dsx_core::vision::MAX_TOKENS)]
    vision_max_tokens: usize,
    /// conversation lineages kept for prefix reuse, including the active one. `1` (default) is the current
    /// single-lineage behaviour with no host parking; `>1` parks inactive lineages in the host cache so `A -> B -> A`
    /// resumes instead of prefilling from token 0.
    #[arg(long, default_value_t = 1)]
    cache_sessions: usize,
    /// hard budget for the host cache of inactive lineages, decimal GB (committed arena memory and the logical host
    /// payload never exceed it). Ignored with `--cache-sessions 1`.
    #[arg(long, default_value_t = 8.0)]
    session_cache_gb: f64,
    /// periodic sparse prefix-anchor interval in prompt tokens (`0` disables anchors): a new agent that shares a
    /// long system/tools prefix can replay only the divergent tail from an earlier anchor.
    #[arg(long, default_value_t = 16384)]
    prefix_anchor_tokens: usize,
    /// forget what automatic tiering learned for this model (usage, GPU and disk measurements, SSD buffer) and start
    /// from the shipped ranking; tiering itself needs no option (docs/tiering.md)
    #[arg(long)]
    tier_reset: bool,
    /// the loop adapter (Looped-DeepSeek-V4.1-Flash: loop.json, entry.safetensors, lora.safetensors): runs the core
    /// layers --loop-passes times per token, about 25% slower decode. Off by default; same as DSX_LOOP.
    #[arg(long = "loop", value_name = "DIR")]
    loop_dir: Option<std::path::PathBuf>,
    /// core passes with --loop (the adapter trains 2-3; 1 is the stock model)
    #[arg(long, value_name = "N", default_value_t = 2)]
    loop_passes: usize,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();
    let mut cli = Cli::parse();
    if let Some(dir) = &cli.loop_dir {
        let l = dsx::looped::Loop::configure(dir, cli.loop_passes)?;
        tracing::info!("loop adapter: {}", l.ident);
    }
    if cli.tier_reset {
        dsx::tier::request_reset();
    }
    if let Some(r) = cli.defer_rank {
        // read once by the engine (handoff::defer) before the model starts
        unsafe { std::env::set_var("DSX_DEFER", r.to_string()) };
    }
    if cli.no_vision {
        cli.vision = None;
    } else if cli.vision.is_none() {
        // vision.safetensors next to the model (the quant repo ships it beside the shards)
        let dir = cli.model.as_ref().and_then(|m| if m.is_dir() { Some(m.clone()) } else { m.parent().map(|p| p.to_path_buf()) });
        cli.vision = dir.map(|d| d.join("vision.safetensors")).filter(|p| p.is_file());
    }
    if cli.vision_max_tokens < 4 {
        anyhow::bail!("--vision-max-tokens {}: an image needs at least 4", cli.vision_max_tokens);
    }
    dsx_core::vision::set_max_tokens(cli.vision_max_tokens);
    if let Some(v) = &cli.vision {
        tracing::info!("vision: {} (at most {} tokens per image)", v.display(), cli.vision_max_tokens);
    }
    if cli.cache_sessions > 1 {
        tracing::info!(
            "session cache: {} lineages, {:.1} GB host budget, prefix anchor every {} tokens",
            cli.cache_sessions,
            cli.session_cache_gb,
            cli.prefix_anchor_tokens
        );
        // the cache's pinned slabs come on top of the expert arena: refuse a budget that cannot fit next to it
        let avail_gb = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|m| m.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok()))
            .map(|kb| kb / 1e6);
        if let Some(avail) = avail_gb {
            let need = cli.arena_gb + cli.session_cache_gb + 8.0;
            if need > avail {
                return Err(anyhow!(
                    "--arena-gb {} + --session-cache-gb {} + 8 GB headroom = {need:.0} GB exceeds the {avail:.0} GB of available RAM",
                    cli.arena_gb,
                    cli.session_cache_gb
                ));
            }
        }
        if cli.session_cache_gb <= 0.0 {
            tracing::warn!("session cache: --session-cache-gb 0 makes every lineage uncacheable (cold prefills only)");
        }
    }
    let tok = Arc::new(match (&cli.tokenizer, &cli.model) {
        (Some(t), _) => Tokenizer::from_file(t).map_err(|e| anyhow!("{}: {e}", t.display()))?,
        (None, Some(m)) if m.is_file() => {
            let g = dsx::gguf::Gguf::open(m)?;
            let s = g.kv.get("dsx.tokenizer_json").and_then(|v| v.as_str()).ok_or_else(|| anyhow!("{} has no dsx.tokenizer_json: pass --tokenizer", m.display()))?;
            s.parse::<Tokenizer>().map_err(|e| anyhow!("dsx.tokenizer_json in {}: {e}", m.display()))?
        }
        _ => return Err(anyhow!("--tokenizer is required unless the model GGUF stores dsx.tokenizer_json")),
    });
    let engine = if cli.mock {
        let (tok, mode, delay) = (tok.clone(), if cli.mock_echo { MockMode::Echo } else { MockMode::Scripted }, cli.mock_delay_ms);
        EngineHandle::spawn(move || {
            let mut m = MockEngine::new(tok, mode);
            m.delay = Duration::from_millis(delay);
            Ok(Box::new(m) as Box<dyn dsx::server::Engine>)
        })?
    } else {
        real(&cli)?
    };
    let cfg = ServerConfig {
        model_name: cli.model_name.clone(),
        ctx: cli.ctx,
        default_max_tokens: cli.max_tokens,
        default_temperature: cli.temperature,
        default_top_p: cli.top_p,
        hesitation_penalty: cli.hesitation_penalty,
        reasoning_effort_default: cli.reasoning_effort_default,
        thinking_budget: cli.thinking_budget,
        thinking_closure: cli.thinking_budget_closure,
        vision: cli.vision.is_some() && !cli.mock,
        api_key: cli.api_key.clone(),
        ..ServerConfig::default()
    };
    let st = AppState::new(engine, tok, cfg)?;
    let listener = tokio::net::TcpListener::bind((cli.host.as_str(), cli.port)).await?;
    tracing::info!("listening on http://{} ({})", listener.local_addr()?, if cli.mock { "mock engine" } else { "dsx engine" });
    dsx::server::serve(listener, st).await?;
    Ok(())
}

#[cfg(feature = "cuda")]
fn real(cli: &Cli) -> Result<EngineHandle> {
    let args = dsx::server::real::RealEngineArgs {
        model: cli.model.clone().ok_or_else(|| anyhow!("--model is required (or --mock)"))?,
        engram: cli.engram.clone(),
        overlay: cli.overlay.clone(),
        ctx: cli.ctx,
        chunk: cli.chunk,
        gpu0_gb: cli.gpu0_gb,
        gpu1_gb: cli.gpu1_gb,
        arena_gb: cli.arena_gb,
        rank: cli.rank.clone(),
        vision: cli.vision.clone(),
        cache_sessions: cli.cache_sessions,
        session_cache_gb: cli.session_cache_gb,
        prefix_anchor_tokens: cli.prefix_anchor_tokens,
        dspark: cli.dspark.clone(),
    };
    EngineHandle::spawn(move || dsx::server::real::real_engine(&args))
}

#[cfg(not(feature = "cuda"))]
fn real(_: &Cli) -> Result<EngineHandle> {
    anyhow::bail!("built without the cuda feature: only --mock is available")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_defaults_from_env_and_flags() {
        // Use a child so concurrent tests never see a modified process environment.
        if std::env::var_os("DSX_TEST_THINKING_CHILD").is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "tests::thinking_defaults_from_env_and_flags"])
                .env("DSX_TEST_THINKING_CHILD", "1")
                .env("DSX_REASONING_EFFORT_DEFAULT", "25")
                .env("DSX_THINKING_BUDGET", "9")
                .env("DSX_THINKING_BUDGET_CLOSURE", "inject")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let cli = Cli::try_parse_from(["dsx-server"]).unwrap();
        assert_eq!(cli.reasoning_effort_default.unwrap(), "25".parse().unwrap());
        assert_eq!(cli.thinking_budget, 9);
        assert_eq!(cli.thinking_budget_closure, dsx::server::engine::ThinkingClosureMode::Inject);
        let cli = Cli::try_parse_from([
            "dsx-server",
            "--reasoning-effort-default",
            "none",
            "--thinking-budget",
            "0",
            "--thinking-budget-closure",
            "ramp",
        ])
        .unwrap();
        assert_eq!(cli.reasoning_effort_default.unwrap(), "none".parse().unwrap());
        assert_eq!(cli.thinking_budget, 0);
        assert_eq!(cli.thinking_budget_closure, dsx::server::engine::ThinkingClosureMode::Ramp);
        for (flag, mode) in [
            ("hard", dsx::server::engine::ThinkingClosureMode::Hard),
            ("ramp", dsx::server::engine::ThinkingClosureMode::Ramp),
            ("inject", dsx::server::engine::ThinkingClosureMode::Inject),
            ("soft", dsx::server::engine::ThinkingClosureMode::Soft),
        ] {
            let cli = Cli::try_parse_from(["dsx-server", "--thinking-budget-closure", flag]).unwrap();
            assert_eq!(cli.thinking_budget_closure, mode);
        }
        assert!(Cli::try_parse_from(["dsx-server", "--reasoning-effort-default", "101"]).is_err());
        assert!(Cli::try_parse_from(["dsx-server", "--thinking-budget-closure", "bogus"]).is_err());
    }

    #[test]
    fn thinking_closure_defaults_to_soft_without_env() {
        if std::env::var_os("DSX_TEST_CLOSURE_DEFAULT_CHILD").is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "tests::thinking_closure_defaults_to_soft_without_env"])
                .env("DSX_TEST_CLOSURE_DEFAULT_CHILD", "1")
                .env_remove("DSX_THINKING_BUDGET_CLOSURE")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let cli = Cli::try_parse_from(["dsx-server"]).unwrap();
        assert_eq!(cli.thinking_budget_closure, dsx::server::engine::ThinkingClosureMode::Soft);
    }
}
