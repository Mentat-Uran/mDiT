use crate::ffi::core::{ffi as core_ffi, LlmTokenSink, SendLlmSessionHandle};
use crate::tokenizer::{Krea2Tokenizer, Qwen35Tokenizer, StreamingUtf8Decoder};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptAssistMode {
    Polish,
    Translate(String),
}

fn normalize_target_lang(raw: Option<&str>) -> String {
    let s = raw.unwrap_or("en").trim();
    if s.is_empty() {
        return "en".to_string();
    }
    let lower = s.to_ascii_lowercase();
    if lower.starts_with("zh") {
        "zh-CN".to_string()
    } else if lower.starts_with("en") {
        "en".to_string()
    } else {
        s.to_string()
    }
}

impl PromptAssistMode {
    pub fn parse(mode: &str, target_lang: Option<&str>) -> Result<Self> {
        match mode.trim().to_ascii_lowercase().as_str() {
            "polish" | "enhance" | "expand" => Ok(Self::Polish),
            "translate" => Ok(Self::Translate(normalize_target_lang(target_lang))),
            other => bail!(
                "Unsupported prompt assist mode '{other}' (expected polish or translate)"
            ),
        }
    }

    pub fn default_temperature(&self) -> f32 {
        match self {
            Self::Polish => 0.45,
            Self::Translate(_) => 0.0,
        }
    }

    pub fn default_repetition_penalty(&self) -> f32 {
        match self {
            Self::Polish => 1.05,
            Self::Translate(_) => 1.0,
        }
    }

    pub fn default_max_new_tokens(&self, user_tokens: usize) -> i32 {
        let u = user_tokens as i32;
        match self {
            Self::Polish => (u.saturating_mul(2).saturating_add(256)).clamp(512, 1536),
            Self::Translate(_) => (u.saturating_mul(2).saturating_add(128)).clamp(512, 2048),
        }
    }

    pub fn system_prompt(&self) -> String {
        match self {
            Self::Polish => {
                "You are an expert text-to-image prompt writer. Rewrite and enrich the user's prompt into a vivid, detailed, cohesive English image generation prompt in 1-2 well-structured, complete paragraphs. Add concrete visual details such as subject appearance, lighting, composition, environment, texture, atmosphere, and color palette while preserving the user's original intent and any quoted text verbatim. Always write the final prompt in English regardless of the input language, and always finish every sentence cleanly. Output ONLY the final English prompt text with no explanations, prefixes, markdown, or surrounding quotes.".to_string()
            }
            Self::Translate(lang) => {
                let target_desc = if lang.eq_ignore_ascii_case("zh-CN") {
                    "natural, accurate, descriptive Simplified Chinese"
                } else if lang.eq_ignore_ascii_case("en") {
                    "natural, accurate, descriptive English"
                } else {
                    lang.as_str()
                };
                format!(
                    "You are a professional translator specializing in image generation prompts. Translate the ENTIRE user prompt into {target_desc} suitable for text-to-image workflows. Preserve all visual details, styles, and exact meaning without omitting, summarizing, or cutting off any sentence. Output ONLY the complete translated text with no explanations, prefixes, markdown, or surrounding quotes."
                )
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct PromptAssistOptions {
    pub mode: PromptAssistMode,
    pub prompt: String,
    pub max_new_tokens: Option<i32>,
    pub temperature: Option<f32>,
    pub top_p: f32,
    pub top_k: i32,
    pub repetition_penalty: Option<f32>,
    pub seed: u64,
}

impl Default for PromptAssistOptions {
    fn default() -> Self {
        Self {
            mode: PromptAssistMode::Polish,
            prompt: String::new(),
            max_new_tokens: None,
            temperature: None,
            top_p: 0.9,
            top_k: 40,
            repetition_penalty: None,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct PromptAssistResult {
    pub text: String,
    pub arch: String,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub load_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub tokens_per_sec: f64,
    pub finish_reason: String,
    pub cancelled: bool,
}

pub enum PromptTokenizer {
    Qwen3Vl(Krea2Tokenizer),
    Qwen35(Qwen35Tokenizer),
}

impl PromptTokenizer {
    pub fn for_arch(arch: &str) -> Result<Self> {
        match arch {
            "qwen3vl" => Ok(Self::Qwen3Vl(Krea2Tokenizer::from_embedded()?)),
            "qwen35" => Ok(Self::Qwen35(Qwen35Tokenizer::from_embedded()?)),
            other => bail!("Unsupported LLM architecture '{other}'"),
        }
    }

    pub fn encode_chat(&self, system: &str, user: &str) -> Vec<i32> {
        match self {
            Self::Qwen3Vl(t) => t.encode_chat(system, user),
            Self::Qwen35(t) => t.encode_chat(system, user, false),
        }
    }

    pub fn count_tokens(&self, text: &str) -> usize {
        match self {
            Self::Qwen3Vl(t) => t.count_tokens(text),
            Self::Qwen35(t) => t.count_tokens(text),
        }
    }

    pub fn stop_token_ids(&self) -> Vec<i32> {
        match self {
            Self::Qwen3Vl(t) => t.stop_token_ids(),
            Self::Qwen35(t) => t.stop_token_ids(),
        }
    }

    pub fn decode(&self, ids: &[i32]) -> String {
        match self {
            Self::Qwen3Vl(t) => t.decode(ids, true),
            Self::Qwen35(t) => t.decode(ids, true),
        }
    }

    pub fn decode_stream_token(&self, dec: &mut StreamingUtf8Decoder, id: i32) -> String {
        match self {
            Self::Qwen3Vl(t) => t.decode_stream_token(dec, id, true),
            Self::Qwen35(t) => t.decode_stream_token(dec, id, true),
        }
    }
}

pub fn build_llm_request(
    tok: &PromptTokenizer,
    opts: &PromptAssistOptions,
) -> Result<core_ffi::LlmGenerateReqFfi> {
    let trimmed = opts.prompt.trim();
    if trimmed.is_empty() {
        bail!("Prompt must be non-empty.");
    }
    let system = opts.mode.system_prompt();
    let user_tokens = tok.count_tokens(trimmed);
    let prompt_ids = tok.encode_chat(&system, trimmed);
    let max_new_tokens = opts
        .max_new_tokens
        .unwrap_or_else(|| opts.mode.default_max_new_tokens(user_tokens))
        .clamp(1, 2048);
    let temperature = opts
        .temperature
        .unwrap_or_else(|| opts.mode.default_temperature())
        .clamp(0.0, 2.0);
    let repetition_penalty = opts
        .repetition_penalty
        .unwrap_or_else(|| opts.mode.default_repetition_penalty())
        .clamp(1.0, 2.0);
    Ok(core_ffi::LlmGenerateReqFfi {
        prompt_ids,
        max_new_tokens,
        temperature,
        top_p: opts.top_p.clamp(0.05, 1.0),
        top_k: opts.top_k.clamp(0, 256),
        repetition_penalty,
        seed: opts.seed,
        stop_token_ids: tok.stop_token_ids(),
    })
}

pub fn finalize_output_text(raw: &str) -> String {
    let mut s = raw.trim();
    if let Some(end_think) = s.find("</think>") {
        s = s[end_think + "</think>".len()..].trim();
    }
    if s.starts_with("```") {
        if let Some(nl) = s.find('\n') {
            s = &s[nl + 1..];
        }
        if let Some(stripped) = s.strip_suffix("```") {
            s = stripped;
        }
        s = s.trim();
    }
    s.to_string()
}

pub fn run_prompt_assist_with<F>(
    arch: &str,
    opts: &PromptAssistOptions,
    cancel: Arc<AtomicBool>,
    on_chunk: Arc<dyn Fn(&str, usize) + Send + Sync>,
    run_fn: F,
) -> Result<PromptAssistResult>
where
    F: FnOnce(
        &core_ffi::LlmGenerateReqFfi,
        LlmTokenSink,
    ) -> Result<core_ffi::LlmGenerateOutFfi>,
{
    let tok = Arc::new(PromptTokenizer::for_arch(arch)?);
    let req = build_llm_request(&tok, opts)?;
    let prompt_tokens = req.prompt_ids.len();

    let tok_cb = Arc::clone(&tok);
    let mut stream_dec = StreamingUtf8Decoder::new();
    let mut count = 0usize;
    let sink = LlmTokenSink::new(cancel, move |tid| {
        count += 1;
        let delta = tok_cb.decode_stream_token(&mut stream_dec, tid);
        if !delta.is_empty() {
            on_chunk(&delta, count);
        }
    });

    let out = run_fn(&req, sink)?;
    let generated_tokens = out.generated_ids.len();
    let raw_text = tok.decode(&out.generated_ids);
    let text = finalize_output_text(&raw_text);
    let tokens_per_sec = if out.decode_ms > 0.0 && generated_tokens > 1 {
        ((generated_tokens - 1) as f64) * 1000.0 / out.decode_ms
    } else {
        0.0
    };

    let finish_reason = if out.cancelled {
        "cancelled"
    } else if out.stopped_by_eos {
        "stop"
    } else {
        "length"
    }
    .to_string();

    Ok(PromptAssistResult {
        text,
        arch: arch.to_string(),
        prompt_tokens,
        generated_tokens,
        load_ms: out.load_ms,
        prefill_ms: out.prefill_ms,
        decode_ms: out.decode_ms,
        tokens_per_sec,
        finish_reason,
        cancelled: out.cancelled,
    })
}

pub fn run_prompt_assist_session(
    session: &mut SendLlmSessionHandle,
    extra_load_ms: f64,
    opts: &PromptAssistOptions,
    cancel: Arc<AtomicBool>,
    on_chunk: Arc<dyn Fn(&str, usize) + Send + Sync>,
) -> Result<PromptAssistResult> {
    let arch = session.0.arch();
    let mut res = run_prompt_assist_with(&arch, opts, cancel, on_chunk, |req, mut sink| {
        Ok(session.0.pin_mut().generate(req, &mut sink)?)
    })?;
    res.load_ms += extra_load_ms;
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn finalize_strips_think_and_fences() {
        assert_eq!(
            finalize_output_text("<think>abc</think>\n\nA golden fox in snow."),
            "A golden fox in snow."
        );
        assert_eq!(
            finalize_output_text("```text\n雨夜霓虹街道\n```"),
            "雨夜霓虹街道"
        );
    }

    #[test]
    #[ignore]
    fn gpu_e2e_prompt_polish_and_translate_both_models() {
        let models = [
            PathBuf::from("models/text_encoders/qwen3vl_4b_fp8_scaled.safetensors"),
            PathBuf::from("models/text_encoders/qwen3.5_9b_w4a8_gptq.safetensors"),
        ];
        for model in models {
            assert!(model.is_file(), "missing model: {}", model.display());
            let mut session = SendLlmSessionHandle(
                core_ffi::create_llm_session(0, &model.to_string_lossy())
                    .expect("create_llm_session failed"),
            );
            let first_load_ms = session.0.load_ms();

            // 1. Long English prompt -> Simplified Chinese (dynamic budget, must stop cleanly at EOS)
            let long_en = "A cinematic wide-angle photograph of a bustling Kyoto backstreet during an autumn rainstorm at dusk. Wet cobblestones reflect the warm amber glow of paper lanterns hanging outside traditional wooden machiya townhouses, while steam rises gently from an open-front ramen stall with a navy blue noren curtain reading \"拉面\". Pedestrians carrying translucent vinyl umbrellas walk past wet maple leaves scattered across the dark stone, with soft volumetric mist drifting between tiled eaves and distant temple pagodas silhouetted against a deep indigo twilight sky. Shot on 35mm film with shallow depth of field, rich natural textures, subtle film grain, and dramatic chiaroscuro lighting.";
            let tr_opts = PromptAssistOptions {
                mode: PromptAssistMode::Translate("zh-CN".to_string()),
                prompt: long_en.to_string(),
                seed: 42,
                ..Default::default()
            };
            let tr = run_prompt_assist_session(
                &mut session,
                first_load_ms,
                &tr_opts,
                Arc::new(AtomicBool::new(false)),
                Arc::new(|_, _| {}),
            )
            .expect("translate failed");
            println!(
                "\n[{}] translate(zh-CN) ({} -> {} tok | finish={} | load={:.0}ms prefill={:.1}ms decode={:.1}ms {:.1} tok/s):\n  {}",
                tr.arch,
                tr.prompt_tokens,
                tr.generated_tokens,
                tr.finish_reason,
                tr.load_ms,
                tr.prefill_ms,
                tr.decode_ms,
                tr.tokens_per_sec,
                tr.text
            );
            assert!(!tr.text.is_empty());
            assert!(!tr.cancelled);
            assert_eq!(tr.finish_reason, "stop", "long translation should terminate cleanly at EOS");

            // 2. Sampled polish reusing the SAME resident session (0 ms reload!)
            let pol_opts = PromptAssistOptions {
                mode: PromptAssistMode::Polish,
                prompt: "一只橘猫坐在木质窗台上看窗外下大雪，暖色台灯和远处雪松林形成冷暖对比".to_string(),
                seed: 123,
                ..Default::default()
            };
            let pol = run_prompt_assist_session(
                &mut session,
                0.0,
                &pol_opts,
                Arc::new(AtomicBool::new(false)),
                Arc::new(|_, _| {}),
            )
            .expect("polish failed");
            println!(
                "[{}] polish (cached! {} -> {} tok | finish={} | load={:.0}ms prefill={:.1}ms decode={:.1}ms {:.1} tok/s):\n  {}",
                pol.arch,
                pol.prompt_tokens,
                pol.generated_tokens,
                pol.finish_reason,
                pol.load_ms,
                pol.prefill_ms,
                pol.decode_ms,
                pol.tokens_per_sec,
                pol.text
            );
            assert_eq!(pol.load_ms, 0.0, "reused session must have 0 ms load");
            assert!(pol.generated_tokens >= 10);
            assert!(!pol.text.is_empty());
            assert_eq!(pol.finish_reason, "stop", "polish should terminate cleanly at EOS");
        }
    }
}
