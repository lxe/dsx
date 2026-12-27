//! V4.1 thinking extensions: continuous numeric effort (1..=100), cumulative per-turn thinking
//! token budgets, and tokenizer-derived soft-landing closure policies.
use super::*;
use deepseek_recipe_encoding::RenderedPrompt;
use deepseek_recipe_encoding::v4::{BOS_TOKEN, SYSTEM_SP_TOKEN};
use serde_json::Value;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EffortDefault(String);

impl std::str::FromStr for EffortDefault {
    type Err = &'static str;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if matches!(s, "none" | "low" | "medium" | "high" | "max") || score(s).is_some() {
            Ok(Self(s.into()))
        } else {
            Err("expected 1..=100, low, medium, high, max or none")
        }
    }
}

fn score(s: &str) -> Option<u8> {
    if !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok().filter(|n| (1..=100).contains(n))
}

pub(super) enum Api {
    Chat,
    Responses,
    Messages,
}

pub(super) fn normalize(v: &mut Value, api: Api, default: Option<&EffortDefault>) -> Result<Option<u8>, ConversionError> {
    let Some(o) = v.as_object_mut() else { return Ok(None) };
    let (parent, field) = match api {
        Api::Chat => {
            let kwargs = o.get("chat_template_kwargs").cloned().unwrap_or_default();
            let on = match o.get("thinking") {
                Some(t) => t.as_bool(),
                None => kwargs["enable_thinking"].as_bool(),
            };
            if let Some(on) = on {
                o.insert("thinking".into(), json!({"type": if on { "enabled" } else { "disabled" }}));
            }
            if !o.contains_key("reasoning_effort") && !kwargs["reasoning_effort"].is_null() {
                o.insert("reasoning_effort".into(), kwargs["reasoning_effort"].clone());
            }
            (o, "reasoning_effort")
        }
        Api::Responses | Api::Messages => {
            let key = if matches!(api, Api::Responses) { "reasoning" } else { "output_config" };
            if default.is_some() && o.get(key).is_none_or(Value::is_null) {
                o.insert(key.into(), json!({}));
            }
            let Some(parent) = o.get_mut(key).and_then(Value::as_object_mut) else { return Ok(None) };
            (parent, "effort")
        }
    };
    if let Some(d) = default.filter(|_| parent.get(field).is_none_or(Value::is_null)) {
        parent.insert(field.into(), json!(d.0));
    }
    let Some(value) = parent.get_mut(field) else { return Ok(None) };
    let n = match value {
        Value::Null => return Ok(None),
        Value::String(s) if matches!(s.as_str(), "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max") => return Ok(None),
        Value::String(s) => score(s),
        _ => value.as_u64().filter(|n| (1..=100).contains(n)).map(|n| n as u8),
    }.ok_or_else(|| ConversionError::bad_request("reasoning_effort must be an integer in 1..=100 or a named effort"))?;
    // deepseek-recipe only accepts named levels; use "high" during conversion so explicit thinking flags still win.
    *value = json!("high");
    Ok(Some(n))
}

pub(super) fn budget(v: &Value, default: usize) -> Result<usize, ConversionError> {
    match (v.get("thinking_token_budget"), v.get("max_thinking_tokens")) {
        (None, None) => Ok(default),
        (Some(_), Some(_)) => Err(ConversionError::bad_request("specify only one of thinking_token_budget and max_thinking_tokens")),
        (Some(n), _) | (_, Some(n)) => n.as_u64().and_then(|i| usize::try_from(i).ok())
            .ok_or_else(|| ConversionError::bad_request("thinking_token_budget (max_thinking_tokens) must be a non-negative integer")),
    }
}

/// Only rewrite the renderer-owned effort digits immediately after BOS + System.
pub(super) fn set_score(rendered: &mut RenderedPrompt, n: u8) -> Result<(), ConversionError> {
    let prefix = format!("{BOS_TOKEN}{SYSTEM_SP_TOKEN}Reasoning Effort: ");
    if !rendered.prompt.strip_prefix(&prefix).is_some_and(|s| s.starts_with("75 (range 1-100,")) {
        return Err(ConversionError::internal("unexpected V4.1 reasoning effort prefix"));
    }
    let digits = n.to_string();
    let end = prefix.len() + 2;
    rendered.prompt.replace_range(prefix.len()..end, &digits);
    Ok(())
}

pub(crate) fn build_close_policy(
    tok: &tokenizers::Tokenizer,
    mode: engine::ThinkingClosureMode,
    open: u32,
    close: u32,
    stop_ids: &[u32],
) -> Arc<engine::ThinkingClosePolicy> {
    let max_bias = std::env::var("DSX_THINKING_RAMP_BIAS")
        .ok()
        .and_then(|s| parse_ramp_bias(&s))
        .unwrap_or_else(|| engine::ThinkingClosePolicy::default_max_bias(mode));
    let custom_wind_down = std::env::var("DSX_THINKING_WIND_DOWN_TEXT").ok();
    build_close_policy_with(tok, mode, open, close, stop_ids, max_bias, custom_wind_down.as_deref())
}

pub(crate) fn parse_ramp_bias(s: &str) -> Option<f32> {
    match s.trim().parse::<f32>() {
        Ok(v) if v.is_finite() && v >= 0.0 => Some(v),
        _ => {
            tracing::warn!(value = %s, "ignoring invalid DSX_THINKING_RAMP_BIAS (expected finite f32 >= 0)");
            None
        }
    }
}

pub(crate) fn build_close_policy_with(
    tok: &tokenizers::Tokenizer,
    mode: engine::ThinkingClosureMode,
    open: u32,
    close: u32,
    stop_ids: &[u32],
    max_bias: f32,
    wind_down_text: Option<&str>,
) -> Arc<engine::ThinkingClosePolicy> {
    let mut strong_end_ids = Vec::new();
    let mut ends_with_nl_ids = Vec::new();
    for (tok_str, id) in tok.get_vocab(false) {
        if !tok_str.contains('\n') && !tok_str.contains('Ċ') {
            continue;
        }
        let Ok(decoded) = tok.decode(&[id], false) else { continue };
        if decoded.ends_with('\n') {
            ends_with_nl_ids.push(id);
            if is_strong_end(&decoded) {
                strong_end_ids.push(id);
            }
        }
    }
    strong_end_ids.sort_unstable();
    strong_end_ids.dedup();
    ends_with_nl_ids.sort_unstable();
    ends_with_nl_ids.dedup();

    let encode_phrase = |phrase: &str| -> Option<Vec<u32>> {
        let enc = tok.encode(phrase, false).ok()?;
        let ids = enc.get_ids();
        if ids.is_empty()
            || ids.contains(&open)
            || ids.contains(&close)
            || ids.iter().any(|t| stop_ids.contains(t))
        {
            return None;
        }
        Some(ids.to_vec())
    };

    let phrase = wind_down_text
        .filter(|s| !s.is_empty())
        .unwrap_or(engine::ThinkingClosePolicy::DEFAULT_WIND_DOWN_TEXT);
    let mut wind_down = encode_phrase(phrase).unwrap_or_else(|| {
        tracing::warn!("wind-down text empty or contained control/stop token; falling back to newline + close");
        encode_phrase("\n").unwrap_or_default()
    });
    wind_down.push(close);

    let wind_down_starts_nl = wind_down.len() > 1
        && tok.decode(&[wind_down[0]], false).is_ok_and(|s| is_pure_nl(&s));

    let mut hard_nl_close = encode_phrase("\n").unwrap_or_default();
    hard_nl_close.push(close);

    Arc::new(engine::ThinkingClosePolicy {
        mode,
        max_bias,
        ramp_frac: 0.15,
        grace_frac: 0.05,
        max_ramp_tokens: 512,
        max_grace_tokens: 204,
        wind_down: Arc::from(wind_down),
        hard_nl_close: Arc::from(hard_nl_close),
        strong_end_ids: Arc::from(strong_end_ids),
        ends_with_nl_ids: Arc::from(ends_with_nl_ids),
        wind_down_starts_nl,
    })
}

fn is_pure_nl(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b == b'\n')
}

fn is_strong_end(s: &str) -> bool {
    if !s.ends_with('\n') {
        return false;
    }
    if s.ends_with("\n\n") {
        return true;
    }
    let before_nl = s.trim_end_matches('\n');
    let before_close = before_nl.trim_end_matches(['"', '\'', ')', ']', '}', '”', '’', '）', '】', '」']);
    before_close.ends_with(['.', '!', '?', '。', '！', '？'])
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::{ThinkingBudget, ThinkingClosePolicy, ThinkingClosureMode};
    use sample::Sampler;
    use std::io::Read;

    #[test]
    fn effort_defaults_and_overrides() {
        for s in ["1", "25", "50", "75", "100", "low", "medium", "high", "max", "none"] {
            assert!(s.parse::<EffortDefault>().is_ok());
        }
        for s in ["", "0", "-5", "101", "abc", "1.5"] {
            assert!(s.parse::<EffortDefault>().is_err());
        }
        let default = "25".parse().unwrap();
        for api in [Api::Chat, Api::Messages, Api::Responses] {
            assert_eq!(normalize(&mut json!({}), api, Some(&default)).unwrap(), Some(25));
        }
        let mut v = json!({"reasoning_effort":"none", "chat_template_kwargs":{"reasoning_effort":1}});
        assert_eq!(normalize(&mut v, Api::Chat, Some(&default)).unwrap(), None);
        assert_eq!(v["reasoning_effort"], "none");
    }

    #[test]
    fn budget_override_and_validation() {
        assert_eq!(budget(&json!({}), 42).unwrap(), 42);
        for k in ["thinking_token_budget", "max_thinking_tokens"] {
            assert_eq!(budget(&json!({k:0}), 42).unwrap(), 0);
            assert_eq!(budget(&json!({k:2}), 42).unwrap(), 2);
            for n in [json!(-1), json!(2.5), json!("2"), json!(true)] {
                assert!(budget(&json!({k:n}), 0).is_err());
            }
        }
        assert!(budget(&json!({"thinking_token_budget":1,"max_thinking_tokens":2}), 0).is_err());
    }

    const OPEN: u32 = 1;
    const CLOSE: u32 = 2;
    const TEXT: u32 = 3;
    const MARKERS: Option<(u32, u32)> = Some((OPEN, CLOSE));

    fn generate(mut b: Option<ThinkingBudget>, choices: &[u32]) -> Vec<u32> {
        let mut sampler = Sampler::new(0.0, 1.0, Some(7));
        choices.iter().map(|&t| {
            let mut logits = [0., 0., 0., 1.];
            logits[t as usize] = 10.;
            let raw = logits;
            let out = sampler.sample_turn(&logits, &mut None, &mut b);
            assert_eq!(logits, raw);
            out
        }).collect()
    }

    #[test]
    fn cumulative_across_blocks_then_mask_reopening() {
        let b = ThinkingBudget::new(3, true, MARKERS, &[OPEN]);
        assert_eq!(generate(b, &[TEXT, CLOSE, TEXT, OPEN, TEXT, TEXT, TEXT, OPEN, OPEN]),
                           [TEXT, CLOSE, TEXT, OPEN, TEXT, TEXT, CLOSE, TEXT, TEXT]);
    }

    #[test]
    fn fresh_turn_ignores_truncated_history_and_detects_mid_turn_open() {
        let prior = ThinkingBudget::new(1, true, MARKERS, &[OPEN]);
        assert_eq!(generate(prior, &[TEXT, TEXT]), [TEXT, CLOSE]);
        let fresh = ThinkingBudget::new(1, true, MARKERS, &[OPEN, TEXT, TEXT]);
        assert_eq!(generate(fresh, &[TEXT, TEXT, OPEN, TEXT, TEXT]), [TEXT, TEXT, OPEN, TEXT, CLOSE]);
        assert_eq!(generate(ThinkingBudget::new(1, true, MARKERS, &[OPEN, TEXT, OPEN]), &[TEXT, TEXT]), [TEXT, CLOSE]);
    }

    #[test]
    fn off_or_disabled_has_no_state() {
        for b in [ThinkingBudget::new(0, true, MARKERS, &[OPEN]), ThinkingBudget::new(1, false, MARKERS, &[OPEN])] {
            assert!(b.is_none());
            assert_eq!(generate(b, &[TEXT, TEXT, OPEN]), [TEXT, TEXT, OPEN]);
        }
    }

    const DOT: u32 = 4;
    const NL: u32 = 5;
    const NL_NL: u32 = 6;
    const STRONG_END: u32 = 7;
    const W1: u32 = 8;
    const W2: u32 = 9;
    const VOCAB: usize = 12;

    fn test_policy(mode: ThinkingClosureMode, wind_down_starts_nl: bool) -> Arc<ThinkingClosePolicy> {
        let wind_down: Arc<[u32]> = if wind_down_starts_nl {
            Arc::from([NL_NL, W1, W2, CLOSE])
        } else {
            Arc::from([W1, W2, CLOSE])
        };
        let mut strong_end_ids = vec![NL_NL, STRONG_END];
        strong_end_ids.sort_unstable();
        let mut ends_with_nl_ids = vec![NL, NL_NL, STRONG_END];
        ends_with_nl_ids.sort_unstable();
        Arc::new(ThinkingClosePolicy {
            mode,
            max_bias: ThinkingClosePolicy::default_max_bias(mode),
            ramp_frac: 0.15,
            grace_frac: 0.05,
            max_ramp_tokens: 512,
            max_grace_tokens: 204,
            wind_down,
            hard_nl_close: Arc::from([NL, CLOSE]),
            strong_end_ids: Arc::from(strong_end_ids),
            ends_with_nl_ids: Arc::from(ends_with_nl_ids),
            wind_down_starts_nl,
        })
    }

    fn logits_for(tok: u32) -> [f32; VOCAB] {
        let mut l = [0.0f32; VOCAB];
        l[tok as usize] = 10.0;
        l
    }

    fn step_one(b: &mut ThinkingBudget, logits: &[f32]) -> u32 {
        let mut sampler = Sampler::new(0.0, 1.0, Some(7));
        let raw = logits.to_vec();
        let tok = b.sample(&mut sampler, logits);
        assert_eq!(logits, raw.as_slice(), "raw logits must never be mutated");
        tok
    }

    fn advance_text(b: &mut ThinkingBudget, n: usize) {
        let l = logits_for(TEXT);
        for _ in 0..n {
            assert_eq!(step_one(b, &l), TEXT);
        }
    }

    #[test]
    fn closure_mode_parse_display_default() {
        assert_eq!(ThinkingClosureMode::default(), ThinkingClosureMode::Soft);
        for (s, m) in [
            ("hard", ThinkingClosureMode::Hard),
            ("ramp", ThinkingClosureMode::Ramp),
            ("inject", ThinkingClosureMode::Inject),
            ("soft", ThinkingClosureMode::Soft),
        ] {
            assert_eq!(s.parse::<ThinkingClosureMode>().unwrap(), m);
            assert_eq!(m.to_string(), s);
        }
        for bad in ["", "SOFT", "none", "auto"] {
            assert!(bad.parse::<ThinkingClosureMode>().is_err());
        }
        assert_eq!(ThinkingClosePolicy::default_max_bias(ThinkingClosureMode::Soft), 6.0);
        assert_eq!(ThinkingClosePolicy::default_max_bias(ThinkingClosureMode::Ramp), 10.0);
        assert_eq!(parse_ramp_bias("4.5"), Some(4.5));
        assert_eq!(parse_ramp_bias("0"), Some(0.0));
        assert_eq!(parse_ramp_bias("-1"), None);
        assert_eq!(parse_ramp_bias("nan"), None);
        assert_eq!(parse_ramp_bias("inf"), None);
    }

    #[test]
    fn ramp_bias_monotonic_without_mutating_raw() {
        let p = test_policy(ThinkingClosureMode::Soft, true);
        let mut b = ThinkingBudget::new_with_policy(100, true, MARKERS, &[OPEN], Some(p)).unwrap();
        // limit=100 -> ramp_tokens=15, ramp_start=85, max_bias=6.0
        advance_text(&mut b, 84);
        // Right before ramp: even close=9.99 must lose to text=10.0 (zero bias).
        let mut pre_ramp = logits_for(TEXT);
        pre_ramp[CLOSE as usize] = 9.99;
        let mut probe_pre = b.clone();
        assert_eq!(step_one(&mut probe_pre, &pre_ramp), TEXT);
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), TEXT);

        let mut prev_bias = 0.0f32;
        for used in 85..100 {
            let expected = 6.0 * ((used - 85 + 1) as f32 / 15.0);
            assert!(expected > prev_bias, "ramp bias must be strictly monotonic");
            prev_bias = expected;

            let mut below = logits_for(TEXT);
            below[CLOSE as usize] = 10.0 - expected - 0.01;
            let mut probe_below = b.clone();
            assert_eq!(step_one(&mut probe_below, &below), TEXT, "used={used} below");

            let mut above = logits_for(TEXT);
            above[CLOSE as usize] = 10.0 - expected + 0.01;
            let mut probe_above = b.clone();
            assert_eq!(step_one(&mut probe_above, &above), CLOSE, "used={used} above");

            assert_eq!(step_one(&mut b, &logits_for(TEXT)), TEXT);
        }
        assert!((prev_bias - 6.0).abs() < 1e-6);
        assert_eq!(b.state_snapshot(), (true, 100, false, 0));
    }

    #[test]
    fn natural_close_during_ramp_preserves_not_forced_and_remaining_budget() {
        let p = test_policy(ThinkingClosureMode::Soft, true);
        let mut b = ThinkingBudget::new_with_policy(100, true, MARKERS, &[OPEN], Some(p)).unwrap();
        advance_text(&mut b, 90);
        assert_eq!(step_one(&mut b, &logits_for(CLOSE)), CLOSE);
        assert_eq!(b.state_snapshot(), (false, 90, false, 0));
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), TEXT);
        assert_eq!(step_one(&mut b, &logits_for(OPEN)), OPEN);
        assert_eq!(b.state_snapshot(), (true, 90, false, 0));
        advance_text(&mut b, 10);
        assert_eq!(b.state_snapshot(), (true, 100, false, 0));
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), TEXT);
        assert_eq!(b.state_snapshot(), (true, 100, false, 1));
    }

    #[test]
    fn natural_close_during_grace_keeps_forced_closed_false() {
        let p = test_policy(ThinkingClosureMode::Soft, true);
        let mut b = ThinkingBudget::new_with_policy(100, true, MARKERS, &[OPEN], Some(p)).unwrap();
        advance_text(&mut b, 100);
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), TEXT);
        assert_eq!(step_one(&mut b, &logits_for(CLOSE)), CLOSE);
        assert_eq!(b.state_snapshot(), (false, 100, false, 2));
        assert_eq!(step_one(&mut b, &logits_for(OPEN)), OPEN);
    }

    #[test]
    fn grace_waits_for_strong_end_and_ignores_bare_dot_and_single_nl() {
        let p = test_policy(ThinkingClosureMode::Soft, true);
        let mut b = ThinkingBudget::new_with_policy(100, true, MARKERS, &[OPEN], Some(p)).unwrap();
        advance_text(&mut b, 100);
        assert_eq!(step_one(&mut b, &logits_for(DOT)), DOT);
        assert!(!b.is_draining());
        assert_eq!(step_one(&mut b, &logits_for(NL)), NL);
        assert!(!b.is_draining());
        assert_eq!(step_one(&mut b, &logits_for(STRONG_END)), STRONG_END);
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), W1);
        assert!(b.is_draining());
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), W2);
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), CLOSE);
        assert!(!b.is_draining());
        assert_eq!(b.state_snapshot(), (false, 100, true, 3));

        let p2 = test_policy(ThinkingClosureMode::Soft, true);
        let mut b2 = ThinkingBudget::new_with_policy(100, true, MARKERS, &[OPEN], Some(p2)).unwrap();
        advance_text(&mut b2, 100);
        for g in 1..=5 {
            assert_eq!(step_one(&mut b2, &logits_for(DOT)), DOT);
            assert!(!b2.is_draining());
            assert_eq!(b2.state_snapshot().3, g);
        }
        assert_eq!(step_one(&mut b2, &logits_for(TEXT)), NL_NL);
        assert_eq!(step_one(&mut b2, &logits_for(TEXT)), W1);
        assert_eq!(step_one(&mut b2, &logits_for(TEXT)), W2);
        assert_eq!(step_one(&mut b2, &logits_for(TEXT)), CLOSE);
        assert_eq!(b2.state_snapshot(), (false, 100, true, 5));
    }

    #[test]
    fn leading_nl_dedup_on_drain_start() {
        let p = test_policy(ThinkingClosureMode::Inject, true);
        let mut b = ThinkingBudget::new_with_policy(100, true, MARKERS, &[OPEN], Some(p)).unwrap();
        advance_text(&mut b, 99);
        assert_eq!(step_one(&mut b, &logits_for(NL)), NL);
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), W1);
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), W2);
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), CLOSE);

        let p = test_policy(ThinkingClosureMode::Inject, true);
        let mut b = ThinkingBudget::new_with_policy(100, true, MARKERS, &[OPEN], Some(p)).unwrap();
        advance_text(&mut b, 100);
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), NL_NL);
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), W1);
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), W2);
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), CLOSE);

        let p = test_policy(ThinkingClosureMode::Soft, false);
        let mut b = ThinkingBudget::new_with_policy(100, true, MARKERS, &[OPEN], Some(p)).unwrap();
        advance_text(&mut b, 100);
        assert_eq!(step_one(&mut b, &logits_for(STRONG_END)), STRONG_END);
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), W1);
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), W2);
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), CLOSE);
    }

    #[test]
    fn drain_preserves_count_skips_and_clears_hesitation_then_masks_open() {
        let p = test_policy(ThinkingClosureMode::Inject, true);
        let mut b = ThinkingBudget::new_with_policy(100, true, MARKERS, &[OPEN], Some(p));
        let mut hes = Some(engine::Hesitation { lambda: 100.0, ids: Arc::new(vec![W1, W2, DOT]), close: CLOSE });
        let mut sampler = Sampler::new(0.0, 1.0, Some(7));

        for _ in 0..100 {
            let l = logits_for(TEXT);
            assert_eq!(sampler.sample_turn(&l, &mut hes, &mut b), TEXT);
        }
        assert!(hes.is_some());
        assert_eq!(b.as_ref().unwrap().state_snapshot(), (true, 100, false, 0));

        for (i, expected) in [NL_NL, W1, W2].into_iter().enumerate() {
            let l = logits_for(TEXT);
            let tok = sampler.sample_turn(&l, &mut hes, &mut b);
            assert_eq!(tok, expected, "drain step {i}");
            assert!(b.as_ref().unwrap().is_draining());
            assert!(hes.is_some(), "hes must stay active until CLOSE");
            assert_eq!(b.as_ref().unwrap().state_snapshot(), (true, 100, false, 0));
        }
        let tok = sampler.sample_turn(&logits_for(TEXT), &mut hes, &mut b);
        assert_eq!(tok, CLOSE);
        assert!(!b.as_ref().unwrap().is_draining());
        assert!(hes.is_none(), "hes must clear when CLOSE is emitted");
        assert_eq!(b.as_ref().unwrap().state_snapshot(), (false, 100, true, 0));

        let mut open_pref = logits_for(OPEN);
        open_pref[TEXT as usize] = 1.0;
        assert_eq!(sampler.sample_turn(&open_pref, &mut hes, &mut b), TEXT);
        assert_eq!(sampler.sample_turn(&open_pref, &mut hes, &mut b), TEXT);
    }

    #[test]
    fn all_four_modes_and_small_limit_hard_fallback() {
        let mut b = ThinkingBudget::new_with_policy(100, true, MARKERS, &[OPEN], Some(test_policy(ThinkingClosureMode::Hard, true))).unwrap();
        advance_text(&mut b, 99);
        let mut pre = logits_for(TEXT);
        pre[CLOSE as usize] = 9.99;
        assert_eq!(step_one(&mut b, &pre), TEXT);
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), CLOSE);
        assert_eq!(b.state_snapshot(), (false, 100, true, 0));

        let mut b = ThinkingBudget::new_with_policy(100, true, MARKERS, &[OPEN], Some(test_policy(ThinkingClosureMode::Inject, true))).unwrap();
        advance_text(&mut b, 99);
        let mut pre = logits_for(TEXT);
        pre[CLOSE as usize] = 9.99;
        assert_eq!(step_one(&mut b, &pre), TEXT);
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), NL_NL);
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), W1);
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), W2);
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), CLOSE);

        let mut b = ThinkingBudget::new_with_policy(100, true, MARKERS, &[OPEN], Some(test_policy(ThinkingClosureMode::Ramp, true))).unwrap();
        advance_text(&mut b, 99);
        let mut at_end = logits_for(TEXT);
        at_end[CLOSE as usize] = 0.01;
        let mut probe = b.clone();
        assert_eq!(step_one(&mut probe, &at_end), CLOSE);
        let mut keep_going = logits_for(TEXT);
        keep_going[TEXT as usize] = 11.0;
        assert_eq!(step_one(&mut b, &keep_going), TEXT);
        let mut strong = logits_for(STRONG_END);
        strong[STRONG_END as usize] = 20.0;
        assert_eq!(step_one(&mut b, &strong), STRONG_END);
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), NL);
        assert_eq!(step_one(&mut b, &logits_for(TEXT)), CLOSE);
        assert_eq!(b.state_snapshot(), (false, 100, true, 1));

        for mode in [ThinkingClosureMode::Soft, ThinkingClosureMode::Ramp, ThinkingClosureMode::Inject] {
            let mut b = ThinkingBudget::new_with_policy(63, true, MARKERS, &[OPEN], Some(test_policy(mode, true))).unwrap();
            advance_text(&mut b, 62);
            let mut pre = logits_for(TEXT);
            pre[CLOSE as usize] = 9.99;
            assert_eq!(step_one(&mut b, &pre), TEXT, "{mode} limit=63 must not ramp");
            assert_eq!(step_one(&mut b, &logits_for(TEXT)), CLOSE, "{mode} limit=63 must hard-close");
            assert_eq!(b.state_snapshot(), (false, 63, true, 0));
        }
    }

    #[test]
    fn real_1214_tokenizer_policy_construction() {
        // Use the bundled V4.1 tokenizer (MIT, DeepSeek; see tests/data/LICENSE-tokenizer).
        let gz = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/tokenizer-v41.json.gz")).unwrap();
        let mut json = Vec::new();
        flate2::read::GzDecoder::new(&gz[..]).read_to_end(&mut json).unwrap();
        let tok = tokenizers::Tokenizer::from_bytes(json).expect("load bundled V4.1 tokenizer");
        let open = tok.token_to_id("<think>").expect("<think>");
        let close = tok.token_to_id("</think>").expect("</think>");
        let stop_ids: Vec<u32> = STOP_TOKENS.iter().map(|s| tok.token_to_id(s).unwrap()).collect();

        let p = build_close_policy_with(&tok, ThinkingClosureMode::Soft, open, close, &stop_ids, 6.0, None);
        assert_eq!(p.mode, ThinkingClosureMode::Soft);
        assert_eq!(p.max_bias, 6.0);
        assert!(p.wind_down_starts_nl, "default wind-down starts with pure newline token");
        assert_eq!(p.wind_down.last().copied(), Some(close));
        assert!(p.wind_down.len() >= 3);
        assert!(!p.wind_down.contains(&open));
        assert!(p.wind_down.iter().all(|id| !stop_ids.contains(id)));
        let decoded_wd = tok.decode(&p.wind_down[..p.wind_down.len() - 1], false).unwrap();
        assert_eq!(decoded_wd, ThinkingClosePolicy::DEFAULT_WIND_DOWN_TEXT);

        assert_eq!(p.hard_nl_close.last().copied(), Some(close));
        assert_eq!(tok.decode(&p.hard_nl_close[..p.hard_nl_close.len() - 1], false).unwrap(), "\n");

        // Sorted and deduped
        assert!(p.strong_end_ids.windows(2).all(|w| w[0] < w[1]));
        assert!(p.ends_with_nl_ids.windows(2).all(|w| w[0] < w[1]));
        // Every strong_end_id must end in \n
        for id in p.strong_end_ids.iter() {
            assert!(p.ends_with_nl_ids.binary_search(id).is_ok());
        }
        // Key known tokens from V4.1 vocab
        for expected_tok in ["ĊĊ", ".ĊĊ", ".Ċ", ").Ċ", ".\"ĊĊ", "ãĢĤĊ"] {
            let id = tok.token_to_id(expected_tok).unwrap_or_else(|| panic!("missing {expected_tok}"));
            assert!(p.strong_end_ids.binary_search(&id).is_ok(), "{expected_tok} (id {id}) should be strong_end");
        }
        let single_nl = tok.token_to_id("Ċ").unwrap();
        assert!(p.ends_with_nl_ids.binary_search(&single_nl).is_ok());
        assert!(p.strong_end_ids.binary_search(&single_nl).is_err());
        let bare_dot = tok.token_to_id(".").unwrap();
        assert!(p.ends_with_nl_ids.binary_search(&bare_dot).is_err());
        assert!(p.strong_end_ids.binary_search(&bare_dot).is_err());

        // Invalid wind_down (contains <think> or stop token or empty) falls back to "\n" + close
        let fallback = build_close_policy_with(&tok, ThinkingClosureMode::Soft, open, close, &stop_ids, 6.0, Some("bad <think> text"));
        assert_eq!(fallback.wind_down.as_ref(), p.hard_nl_close.as_ref());
        assert!(fallback.wind_down_starts_nl);
        let fallback_empty = build_close_policy_with(&tok, ThinkingClosureMode::Soft, open, close, &stop_ids, 6.0, Some(""));
        assert_eq!(fallback_empty.wind_down.as_ref(), p.wind_down.as_ref());
    }
}
