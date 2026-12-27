//! OpenAI / Anthropic compatible HTTP API over one engine thread, built on DeepSeek's `deepseek-recipe` crates:
//! request -> Conversation -> V4.1 prompt -> token ids -> engine -> token ids -> StreamProcessor -> protocol events.
//! Text only: image inputs are rejected.

pub mod auth;
pub mod engine;
pub mod mock;
pub mod sample;
pub mod webui;
mod thinking;
pub use thinking::EffortDefault;
use thinking::Api;

use std::pin::{Pin, pin};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use deepseek_recipe::anthropic::MessagesRequest;
use deepseek_recipe::openai::{ChatCompletionRequest, ResponsesRequest};
use deepseek_recipe::request::{ConversationRequest, ConversionError, ConversionOptions, ProtocolRequest};
use deepseek_recipe::response::ProtocolResponse;
use deepseek_recipe::stream::{ChunkGenerator, InferenceChunk, InferenceFinishReason, PromptUsage, StreamProcessor};
use deepseek_recipe::util::append_delta::AppendDelta;
use deepseek_recipe_encoding::PromptEncoding;
use deepseek_recipe_core::multimodal::ImageSource;
use crate::vision::ImageInput;
use deepseek_recipe_encoding::v4::dsv41::DeepseekV41Encoding;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::json;
use tokenizers::Tokenizer;
use tokio_stream::{Stream, StreamExt};

pub use engine::{BatchEngine, Engine, EngineHandle, Event, Finish, GenParams, GenStats, Hesitation};

/// Tokens that end generation (never forwarded to the parser).
pub const STOP_TOKENS: [&str; 2] = ["<｜end▁of▁sentence｜>", "<｜User｜>"];

#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// reported by /v1/models and used when a request names no model
    pub model_name: String,
    /// context window: prompt + generated tokens
    pub ctx: usize,
    /// generation cap when the request sets none
    pub default_max_tokens: usize,
    pub default_temperature: f32,
    pub default_top_p: f32,
    /// hesitation-token logit penalty while reasoning; 0 = off. Requests can set `hesitation_penalty`.
    pub hesitation_penalty: f32,
    /// effort when omitted by the client (1..=100, low, medium, high, max or none)
    pub reasoning_effort_default: Option<EffortDefault>,
    /// total reasoning tokens per turn across all thinking blocks (0 = unlimited)
    pub thinking_budget: usize,
    /// how to close an active thinking block when `thinking_budget` is reached
    pub thinking_closure: engine::ThinkingClosureMode,
    /// the engine has the vision tower loaded: image inputs are accepted
    pub vision: bool,
    /// required from every API request, as `Authorization: Bearer <key>` or `x-api-key: <key>`; None = open
    pub api_key: Option<String>,
    /// SSE comment interval while nothing else is sent (long prefills)
    pub keepalive: Duration,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            model_name: "deepseek-v4.1-flash".into(),
            ctx: 32768,
            default_max_tokens: 8192,
            default_temperature: 1.0,
            default_top_p: 1.0,
            hesitation_penalty: 0.0,
            reasoning_effort_default: None,
            thinking_budget: 0,
            thinking_closure: engine::ThinkingClosureMode::Soft,
            vision: false,
            api_key: None,
            keepalive: Duration::from_secs(10),
        }
    }
}

pub struct AppState {
    pub engine: EngineHandle,
    pub tok: Arc<Tokenizer>,
    pub cfg: ServerConfig,
    stop_ids: Vec<u32>,
    /// single-token spellings of HESITATION_WORDS, and the reasoning delimiters
    hes_ids: Arc<Vec<u32>>,
    think: Option<(u32, u32)>,
    thinking_policy: Option<Arc<engine::ThinkingClosePolicy>>,
}

/// Words a quantized model over-uses when it second-guesses itself (Lotfi et al., arXiv 2606.00206). Each is
/// penalized in the spellings the tokenizer has as one token: as is, lowercase, with a leading space.
pub const HESITATION_WORDS: [&str; 16] = [
    "Wait", "But", "Alternatively", "Hmm", "However", "Actually", "Hold", "Perhaps", "Maybe", "Oh", "Oops", "Instead",
    "Again", "Recheck", "Double", "Verify",
];

impl AppState {
    pub fn new(engine: EngineHandle, tok: Arc<Tokenizer>, mut cfg: ServerConfig) -> anyhow::Result<Arc<Self>> {
        // an empty --api-key would be a lock whose key is the empty string; treat it as what it is, no lock
        if cfg.api_key.as_deref().is_some_and(|k| k.trim().is_empty()) {
            tracing::warn!("api key: empty, the API is unauthenticated");
            cfg.api_key = None;
        }
        match &cfg.api_key {
            Some(k) => {
                tracing::info!("api key: required on the API routes ({} chars)", k.len());
                if k.trim() != k {
                    tracing::warn!("api key: leading or trailing whitespace, it is compared verbatim");
                }
                if k.len() < 16 {
                    tracing::warn!("api key: {} chars is short; 32 random hex chars is better (openssl rand -hex 32)", k.len());
                }
            }
            None => tracing::info!("api key: none, the API is open to anyone who can reach the port"),
        }
        let stop_ids: Vec<u32> = STOP_TOKENS
            .iter()
            .map(|t| tok.token_to_id(t).ok_or_else(|| anyhow::anyhow!("tokenizer has no {t} token: not a DeepSeek V4.1 tokenizer?")))
            .collect::<anyhow::Result<_>>()?;
        let mut hes: Vec<u32> = vec![];
        for w in HESITATION_WORDS {
            let lw = w.to_lowercase();
            for v in [w.to_string(), lw.clone(), format!(" {w}"), format!(" {lw}")] {
                if let Some(id) = tok.token_to_id(&v).or_else(|| {
                    let e = tok.encode(v.as_str(), false).ok()?;
                    (e.get_ids().len() == 1).then(|| e.get_ids()[0])
                }) {
                    hes.push(id);
                }
            }
        }
        hes.sort_unstable();
        hes.dedup();
        let think = tok.token_to_id("<think>").zip(tok.token_to_id("</think>"));
        let thinking_policy = think.map(|(open, close)| {
            let p = thinking::build_close_policy(&tok, cfg.thinking_closure, open, close, &stop_ids);
            tracing::info!(
                mode = %p.mode,
                max_bias = p.max_bias,
                wind_down_tokens = p.wind_down.len(),
                wind_down_starts_nl = p.wind_down_starts_nl,
                strong_end_tokens = p.strong_end_ids.len(),
                ends_with_nl_tokens = p.ends_with_nl_ids.len(),
                "thinking closure policy"
            );
            p
        });
        tracing::info!(tokens = hes.len(), "hesitation penalty: {} tokens, default {}", hes.len(), cfg.hesitation_penalty);
        Ok(Arc::new(Self { engine, tok, cfg, stop_ids, hes_ids: Arc::new(hes), think, thinking_policy }))
    }
}

pub fn router(st: Arc<AppState>) -> Router {
    // everything that runs the model or reports on it: behind the key when one is set
    let api = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(messages))
        .route("/v1/messages/count_tokens", post(count_tokens))
        .route("/v1/responses", post(responses))
        .route("/v1/models", get(models))
        .route("/props", get(webui::props))
        .route("/slots", get(webui::slots))
        .route("/tools", get(webui::no_tools).post(webui::no_tools))
        .route("/v1/streams/lookup", post(webui::no_streams))
        .route_layer(middleware::from_fn_with_state(st.clone(), auth::require_key));
    // open: health checks, and the UI shell and its assets, which load before the UI can ask for a key
    // (a browser cannot put a header on a <script src>)
    let open = Router::new()
        .route("/health", get(health))
        .route("/v1/health", get(health))
        .fallback(get(webui::asset));
    // request bodies up to 32 MB (base64 images; axum's default is 2 MB)
    api.merge(open).layer(axum::extract::DefaultBodyLimit::max(32 * 1024 * 1024)).with_state(st)
}

pub async fn serve(listener: tokio::net::TcpListener, st: Arc<AppState>) -> std::io::Result<()> {
    if st.cfg.api_key.is_none() {
        if let Some(a) = listener.local_addr().ok().filter(|a| !a.ip().is_loopback()) {
            tracing::warn!("{a} is not loopback and there is no api key: anyone who can reach this port can use the model");
        }
    }
    // ConnectInfo hands auth::require_key the peer address for its rejection log
    axum::serve(listener, router(st).into_make_service_with_connect_info::<std::net::SocketAddr>()).await
}

// ---- errors

#[derive(Clone, Copy, PartialEq)]
enum Proto {
    OpenAi,
    Anthropic,
}

/// Which protocol's error envelope a path expects: Anthropic under /v1/messages, OpenAI everywhere else.
fn proto_for(path: &str) -> Proto {
    if path.starts_with("/v1/messages") { Proto::Anthropic } else { Proto::OpenAi }
}

struct ApiError(Proto, ConversionError);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = StatusCode::from_u16(self.1.status_code()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let body = match self.0 {
            Proto::OpenAi => serde_json::to_value(self.1.into_response()).unwrap_or_default(),
            Proto::Anthropic => {
                let kind = if status.is_client_error() { "invalid_request_error" } else { "api_error" };
                json!({"type": "error", "error": {"type": kind, "message": self.1.to_string()}})
            }
        };
        (status, axum::Json(body)).into_response()
    }
}

fn parse<T: DeserializeOwned>(body: &[u8]) -> Result<T, ConversionError> {
    serde_json::from_slice(body).map_err(|e| ConversionError::bad_request(format!("invalid JSON request: {e}")))
}

struct Parsed<T> {
    req: T,
    hesitation: Option<f32>,
    effort: Option<u8>,
    budget: usize,
}

/// parse, filling in this server's model name when the request has none (llama.cpp's web UI omits it in
/// single-model mode; there is only one model here anyway)
fn parse_with_model<T: DeserializeOwned>(st: &AppState, body: &[u8], api: Api) -> Result<Parsed<T>, ConversionError> {
    let mut v: serde_json::Value = parse(body)?;
    if let Some(o) = v.as_object_mut() {
        if !o.get("model").is_some_and(|m| m.as_str().is_some_and(|s| !s.is_empty())) {
            o.insert("model".into(), json!(st.cfg.model_name));
        }
    }
    let effort = thinking::normalize(&mut v, api, st.cfg.reasoning_effort_default.as_ref())?;
    let budget = thinking::budget(&v, st.cfg.thinking_budget)?;
    let hesitation = v.get("hesitation_penalty").and_then(|x| x.as_f64()).map(|x| x as f32);
    let req = serde_json::from_value(v).map_err(|e| ConversionError::bad_request(format!("invalid JSON request: {e}")))?;
    Ok(Parsed { req, hesitation, effort, budget })
}

// ---- routes

async fn chat_completions(State(st): State<Arc<AppState>>, body: Bytes) -> Result<Response, ApiError> {
    let e = |err| ApiError(Proto::OpenAi, err);
    let p: Parsed<ChatCompletionRequest> = parse_with_model(&st, &body, Api::Chat).map_err(e)?;
    let (seed, include_usage) = (p.req.seed, p.req.include_usage());
    let conv = p.req.convert(ConversionOptions::default()).map_err(e)?;
    let streaming = conv.stream;
    run::<ChatCompletionRequest>(st, conv, "chatcmpl-", seed, p.hesitation, p.effort, p.budget, |g| if streaming { g.with_include_usage(include_usage) } else { g })
        .await
        .map_err(e)
}

async fn messages(State(st): State<Arc<AppState>>, body: Bytes) -> Result<Response, ApiError> {
    let e = |err| ApiError(Proto::Anthropic, err);
    let p: Parsed<MessagesRequest> = parse_with_model(&st, &body, Api::Messages).map_err(e)?;
    let conv = p.req.convert(ConversionOptions::default()).map_err(e)?;
    run::<MessagesRequest>(st, conv, "msg_", None, p.hesitation, p.effort, p.budget, |g| g).await.map_err(e)
}

async fn responses(State(st): State<Arc<AppState>>, body: Bytes) -> Result<Response, ApiError> {
    let e = |err| ApiError(Proto::OpenAi, err);
    let p: Parsed<ResponsesRequest> = parse_with_model(&st, &body, Api::Responses).map_err(e)?;
    let custom = p.req.custom_tool_names();
    let conv = p.req.convert(ConversionOptions::default()).map_err(e)?;
    run::<ResponsesRequest>(st, conv, "resp_", None, p.hesitation, p.effort, p.budget, move |g| g.with_custom_tool_names(custom)).await.map_err(e)
}

/// Anthropic token counting: the exact prompt length this server would prefill.
async fn count_tokens(State(st): State<Arc<AppState>>, body: Bytes) -> Result<Response, ApiError> {
    let e = |err| ApiError(Proto::Anthropic, err);
    let p: Parsed<MessagesRequest> = parse_with_model(&st, &body, Api::Messages).map_err(e)?;
    let conv = p.req.convert(ConversionOptions::default()).map_err(e)?;
    let (ids, _) = encode_effort(&st, &conv, p.effort).map_err(e)?;
    Ok(axum::Json(json!({"input_tokens": ids.len()})).into_response())
}

async fn models(State(st): State<Arc<AppState>>) -> Response {
    let created = now();
    axum::Json(json!({
        "object": "list",
        "data": [{"id": st.cfg.model_name, "object": "model", "created": created, "owned_by": "dsx",
                  "display_name": st.cfg.model_name, "type": "model", "context_length": st.cfg.ctx}],
    }))
    .into_response()
}

async fn health(State(st): State<Arc<AppState>>) -> Response {
    axum::Json(json!({"status": "ok", "model": st.cfg.model_name, "pending": st.engine.pending()})).into_response()
}

// ---- the shared request path

type Gen<T> = <<T as ProtocolRequest>::Response as ProtocolResponse>::ChunkGenerator;
type Chunk<T> = <Gen<T> as ChunkGenerator>::Chunk;

/// Render + tokenize the conversation (V4.1 template). Rejects images.
pub fn encode(st: &AppState, conv: &ConversationRequest) -> Result<(Vec<u32>, Vec<ImageInput>), ConversionError> {
    encode_effort(st, conv, None)
}

fn encode_effort(st: &AppState, conv: &ConversationRequest, effort: Option<u8>) -> Result<(Vec<u32>, Vec<ImageInput>), ConversionError> {
    let mut rendered = DeepseekV41Encoding::new().render_conversation(&conv.conversation);
    if let Some(n) = effort.filter(|_| conv.conversation.thinking_mode) {
        thinking::set_score(&mut rendered, n)?;
    }
    if !rendered.image_sources.is_empty() && !st.cfg.vision {
        return Err(ConversionError::bad_request(format!(
            "this server was started without the vision weights (--vision); the request has {} image(s)",
            rendered.image_sources.len()
        )));
    }
    tracing::debug!(prompt = rendered.prompt, "rendered prompt");
    // the template writes `<｜image｜>`; tokenizer revisions spell the image token differently (1017:
    // `<｜deepseek_image｜>`), so use whatever this tokenizer has at the image token id
    let prompt = match st.tok.id_to_token(crate::vision::IMAGE_TOKEN_ID) {
        Some(t) if !rendered.image_sources.is_empty() => rendered.prompt.replace(deepseek_recipe_core::multimodal::IMAGE_SPECIAL_TOKEN, &t),
        _ => rendered.prompt.clone(),
    };
    let enc = st.tok.encode(prompt.as_str(), false).map_err(|e| ConversionError::internal(format!("tokenizer: {e}")))?;
    let bytes = rendered
        .image_sources
        .iter()
        .map(|s| match s {
            ImageSource::DataUrl { data_url, .. } => crate::vision::data_url_bytes(data_url).map_err(|e| ConversionError::bad_request(e.to_string())),
            ImageSource::Bytes { data, .. } => Ok(data.clone()),
            ImageSource::Url { .. } => Err(ConversionError::bad_request("remote image URLs are not fetched by this server; send the image as a data URL (base64)")),
        })
        .collect::<Result<Vec<_>, _>>()?;
    crate::vision::expand(enc.get_ids(), bytes).map_err(|e| ConversionError::bad_request(e.to_string()))
}

async fn run<T>(
    st: Arc<AppState>,
    conv: ConversationRequest,
    id_prefix: &str,
    seed: Option<u64>,
    hesitation: Option<f32>,
    effort: Option<u8>,
    budget: usize,
    configure: impl FnOnce(Gen<T>) -> Gen<T>,
) -> Result<Response, ConversionError>
where
    T: ProtocolRequest,
    Chunk<T>: Serialize + Send,
{
    let (prompt, images) = encode_effort(&st, &conv, effort)?;
    let cfg = &st.cfg;
    let lambda = hesitation.unwrap_or(cfg.hesitation_penalty);
    let hesitation = match st.think {
        Some((open, close)) if lambda > 0.0 && prompt.last() == Some(&open) => Some(Hesitation { lambda, ids: st.hes_ids.clone(), close }),
        _ => None,
    };
    if prompt.len() >= cfg.ctx {
        return Err(ConversionError::bad_request(format!(
            "prompt is {} tokens; this server's context window is {} tokens",
            prompt.len(),
            cfg.ctx
        )));
    }
    let io = &conv.inference_options;
    let room = cfg.ctx - prompt.len();
    let params = GenParams {
        max_new: io.max_tokens.map(|m| m as usize).unwrap_or(cfg.default_max_tokens).min(room),
        temperature: io.temperature.unwrap_or(cfg.default_temperature),
        top_p: io.top_p.unwrap_or(cfg.default_top_p),
        seed,
        stop_token_ids: st.stop_ids.clone(),
        hesitation,
        thinking_budget: engine::ThinkingBudget::new_with_policy(budget, conv.conversation.thinking_mode, st.think, &prompt, st.thinking_policy.clone()),
        images: Arc::new(images),
    };
    let id = engine::request_id(id_prefix);
    let model = conv.model.clone().filter(|m| !m.is_empty()).unwrap_or_else(|| cfg.model_name.clone());
    let c = &conv.conversation;
    let named_effort = effort.is_none().then(|| tracing::field::debug(&c.reasoning_effort));
    tracing::info!(
        %id, %model, stream = conv.stream, thinking = c.thinking_mode, effort = named_effort, reasoning_effort = effort,
        thinking_budget = params.thinking_budget.as_ref().map(|_| budget),
        thinking_closure = params.thinking_budget.as_ref().map(|_| cfg.thinking_closure.as_str()),
        messages = c.messages.len(), tools = c.tools.len(), temperature = params.temperature, top_p = params.top_p, hesitation = params.hesitation.as_ref().map_or(0.0, |h| h.lambda),
        "request"
    );
    let generator = configure(T::chunk_generator(&conv, id.clone(), model.clone()));
    let processor = StreamProcessor::new(generator, conv.parsing_options).with_tokenizer(st.tok.clone());
    let n_prompt = prompt.len();
    let rx = st.engine.submit(id.clone(), prompt, params).map_err(|e| ConversionError::internal(e.to_string()))?;
    let failed = Arc::new(Mutex::new(None::<String>));
    let timing = Arc::new(Mutex::new(Timing::new()));
    let inference = inference_stream(rx, n_prompt, failed.clone(), timing.clone());

    // Responses echoes the request settings. Keep the recipe's conversion placeholder
    // out of response objects, including the snapshots carried by SSE events.
    let echo_effort = effort.filter(|_| id_prefix == "resp_");
    if !conv.stream {
        let mut resp = T::Response::new(id, model, now(), n_prompt, 0);
        let mut chunks = pin!(processor.process(inference));
        while let Some(chunk) = chunks.next().await {
            resp.append(chunk.map_err(|e| ConversionError::internal(e.to_string()))?);
        }
        if let Some(err) = failed.lock().unwrap().take() {
            return Err(ConversionError::internal(format!("engine error: {err}")));
        }
        if let Some(n) = echo_effort {
            let mut value = serde_json::to_value(resp).map_err(|e| ConversionError::internal(e.to_string()))?;
            value["reasoning"]["effort"] = json!(n);
            return Ok(axum::Json(value).into_response());
        }
        return Ok(axum::Json(resp).into_response());
    }

    let events = processor.process(inference).map(move |chunk| {
        let chunk = chunk.map_err(|e| std::io::Error::other(e.to_string()))?;
        let event = <T::Response as ProtocolResponse>::chunk_event_type(&chunk);
        let data = match (echo_effort, event) {
            (Some(n), Some("response.created" | "response.in_progress" | "response.completed" | "response.incomplete")) => {
                let mut value = serde_json::to_value(&chunk).map_err(std::io::Error::other)?;
                value["response"]["reasoning"]["effort"] = json!(n);
                value.to_string()
            }
            _ => serde_json::to_string(&chunk).map_err(std::io::Error::other)?,
        };
        Ok::<_, std::io::Error>(match event {
            Some(ev) => format!("event: {ev}\ndata: {data}\n\n"),
            None => format!("data: {data}\n\n"),
        })
    });
    // llama.cpp extension for chat completions: a last chunk with `timings` (its web UI shows tok/s from it)
    let llama_timings = id_prefix == "chatcmpl-";
    let (tid, tmodel) = (id.clone(), model.clone());
    let timings = tokio_stream::iter([()]).filter_map(move |_| {
        llama_timings.then(|| {
            let t = timing.lock().unwrap().json(n_prompt);
            Ok(format!("data: {}\n\n", json!({"id": tid, "object": "chat.completion.chunk", "model": tmodel, "choices": [], "timings": t})))
        })
    });
    let done = <T::Response as ProtocolResponse>::done_message().map(|m| Ok(format!("data: {m}\n\n")));
    let events = events.chain(timings).chain(tokio_stream::iter(done));
    // SSE comments keep idle connections (long prefill, slow decode) alive; parsers ignore them
    let events = events.timeout(cfg.keepalive).map(|r| r.unwrap_or_else(|_| Ok(": keep-alive\n\n".to_string())));
    let mut res = Response::new(Body::from_stream(events));
    let h = res.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream; charset=utf-8"));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    Ok(res)
}

/// Engine events -> recipe inference chunks. Dropping the stream drops the receiver, which cancels generation.
fn inference_stream(
    rx: tokio::sync::mpsc::UnboundedReceiver<Event>,
    n_prompt: usize,
    failed: Arc<Mutex<Option<String>>>,
    timing: Arc<Mutex<Timing>>,
) -> Pin<Box<dyn Stream<Item = InferenceChunk> + Send>> {
    // `Ready` carries the prompt usage, so it waits for the engine's `Prefilled` (the cache-hit count); an engine
    // that does not report one gets `Ready` with 0 just before its first other event, as before.
    let ready = move |cached: usize| InferenceChunk::Ready {
        system_fingerprint: Some("dsx".into()),
        prompt_usage: PromptUsage { prompt_tokens: n_prompt, prompt_cache_hit_tokens: cached.min(n_prompt) },
    };
    Box::pin(ReadyFirst { rx, ready_sent: false, pending: None, ended: false, ready, failed, timing })
}

/// Engine events -> inference chunks, `Ready` first (see `inference_stream`).
struct ReadyFirst<F> {
    rx: tokio::sync::mpsc::UnboundedReceiver<Event>,
    ready_sent: bool,
    /// the chunk that follows a `Ready` sent ahead of it
    pending: Option<InferenceChunk>,
    ended: bool,
    ready: F,
    failed: Arc<Mutex<Option<String>>>,
    timing: Arc<Mutex<Timing>>,
}

impl<F: Fn(usize) -> InferenceChunk + Unpin> Stream for ReadyFirst<F> {
    type Item = InferenceChunk;

    fn poll_next(self: Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> std::task::Poll<Option<InferenceChunk>> {
        use std::task::Poll;
        let this = self.get_mut();
        if let Some(c) = this.pending.take() {
            return Poll::Ready(Some(c));
        }
        loop {
            if this.ended {
                return Poll::Ready(None);
            }
            let ev = match this.rx.poll_recv(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(ev) => ev,
            };
            let next = match ev {
                Some(Event::Prefilled { cached_prompt_tokens }) => {
                    if this.ready_sent {
                        continue;
                    }
                    this.ready_sent = true;
                    return Poll::Ready(Some((this.ready)(cached_prompt_tokens)));
                }
                Some(Event::Token(t)) => {
                    this.timing.lock().unwrap().token();
                    Some(InferenceChunk::Token { token_id: t })
                }
                Some(Event::Done { finish: Finish::Stop }) => Some(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Stop }),
                Some(Event::Done { finish: Finish::Length }) => Some(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length }),
                Some(Event::Done { finish: Finish::Cancelled }) | None => None,
                Some(Event::Error(e)) => {
                    *this.failed.lock().unwrap() = Some(e);
                    None
                }
            };
            if next.is_none() {
                this.ended = true;
            }
            if !this.ready_sent {
                this.ready_sent = true;
                this.pending = next;
                return Poll::Ready(Some((this.ready)(0)));
            }
            return Poll::Ready(next);
        }
    }
}

/// Request timing as seen by the HTTP layer: prompt = submit -> first token, predicted = first -> last token.
struct Timing {
    start: std::time::Instant,
    first: Option<std::time::Instant>,
    last: Option<std::time::Instant>,
    n: usize,
}

impl Timing {
    fn new() -> Self {
        Self { start: std::time::Instant::now(), first: None, last: None, n: 0 }
    }
    fn token(&mut self) {
        let t = std::time::Instant::now();
        self.first.get_or_insert(t);
        self.last = Some(t);
        self.n += 1;
    }
    /// llama.cpp's `timings` object
    fn json(&self, n_prompt: usize) -> serde_json::Value {
        let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1e3;
        let prompt_ms = self.first.map_or(0.0, |f| ms(self.start, f));
        // the first token comes with the prefill; decode speed is over the tokens after it
        let predicted_ms = match (self.first, self.last) { (Some(f), Some(l)) => ms(f, l), _ => 0.0 };
        let dn = self.n.saturating_sub(1);
        json!({
            "prompt_n": n_prompt, "prompt_ms": prompt_ms,
            "prompt_per_second": if prompt_ms > 0.0 { n_prompt as f64 * 1e3 / prompt_ms } else { 0.0 },
            "predicted_n": self.n, "predicted_ms": predicted_ms,
            "predicted_per_second": if predicted_ms > 0.0 { dn as f64 * 1e3 / predicted_ms } else { 0.0 },
        })
    }
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}
