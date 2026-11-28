//! CloneOS Frontier LLM Client (`cloneos-llm`).
//!
//! Native async clients for **Anthropic Claude**, **Google Gemini**, and **OpenAI / OpenRouter**,
//! with:
//! - Ephemeral KV-cache breakpoints & strict alternating wire-role coalescing
//! - Empty `tools` array omission (for `BlindAuditor` & `BioMysteryBench` Rubric Judge calls)
//! - Multimodal `image_path` frames on both `Role::User` and `Role::Tool` (`sys_inspect` `grid_crop`)
//! - Exponential backoff + `Retry-After` handling on HTTP `429` / `5xx` / `529` & transient transport errors

use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use base64::Engine;
use cloneos_mmu::{compute_prefix_sha256, Role, SyscallInvocation, TurnMessage};
use parking_lot::Mutex;
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::fs;
use std::path::Path;
use std::time::Duration;

const MAX_HTTP_ATTEMPTS: u32 = 5;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LlmUsage {
    pub input_tokens: u64,
    pub cached_read_tokens: u64,
    pub cache_write_tokens: u64,
    pub output_tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmResponse {
    pub text: String,
    pub tool_calls: Vec<SyscallInvocation>,
    pub usage: LlmUsage,
}

#[async_trait]
pub trait LlmProvider: Send + Sync {
    fn model_name(&self) -> &str;
    async fn complete(
        &self,
        system_prompt: &str,
        tools_schema: &Value,
        messages: &[TurnMessage],
    ) -> Result<LlmResponse>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vendor {
    Anthropic,
    Gemini,
    OpenAiCompatible,
}

impl Vendor {
    pub fn infer(model: &str) -> Self {
        let lower = model.to_lowercase();
        // OpenRouter `vendor/model` slugs always speak OpenAI-compatible `/chat/completions`
        if lower.contains('/') {
            return Self::OpenAiCompatible;
        }
        if lower.starts_with("claude")
            || lower.contains("fable")
            || lower.contains("sonnet")
            || lower.contains("opus")
        {
            Self::Anthropic
        } else if lower.starts_with("gemini") {
            Self::Gemini
        } else {
            Self::OpenAiCompatible
        }
    }
}

pub fn is_retryable_status(status: StatusCode) -> bool {
    matches!(
        status.as_u16(),
        408 | 409 | 425 | 429 | 500 | 502 | 503 | 504 | 529
    )
}

pub fn compute_retry_delay(attempt_idx: u32, retry_after_header: Option<&str>) -> Duration {
    if let Some(ra) = retry_after_header {
        if let Ok(secs) = ra.trim().parse::<u64>() {
            return Duration::from_secs(secs.clamp(1, 45));
        }
    }
    let exp_secs = 1u64.checked_shl(attempt_idx.min(4)).unwrap_or(16);
    Duration::from_millis(exp_secs * 1_000 + u64::from(attempt_idx) * 175)
}

fn infer_image_mime(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        _ => "image/png",
    }
}

/// Builds Anthropic `/v1/messages` request JSON, coalescing adjacent `"user"` turns, omitting
/// `"tools"` when empty, and placing at most 3 ephemeral `cache_control` breakpoints.
pub fn build_anthropic_payload(
    model: &str,
    system_prompt: &str,
    tools_schema: &Value,
    messages: &[TurnMessage],
) -> Value {
    let mut anth_tools = Vec::new();
    if let Some(arr) = tools_schema.as_array() {
        for (idx, t) in arr.iter().enumerate() {
            let mut tool_obj = json!({
                "name": t["name"],
                "description": t["description"],
                "input_schema": t["parameters"],
            });
            if idx + 1 == arr.len() {
                tool_obj["cache_control"] = json!({"type": "ephemeral"});
            }
            anth_tools.push(tool_obj);
        }
    }

    let mut anth_msgs: Vec<Value> = Vec::new();
    for m in messages {
        let (wire_role, mut blocks) = match m.role {
            Role::User => {
                let mut b = vec![json!({ "type": "text", "text": m.content })];
                if let Some(img_path) = &m.image_path {
                    if let Ok(bytes) = fs::read(img_path) {
                        let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                        let mime = infer_image_mime(img_path);
                        b.push(json!({
                            "type": "image",
                            "source": { "type": "base64", "media_type": mime, "data": b64 }
                        }));
                    }
                }
                ("user", b)
            }
            Role::Assistant => {
                let mut b = Vec::new();
                if !m.content.is_empty() {
                    b.push(json!({ "type": "text", "text": m.content }));
                }
                for tc in &m.tool_calls {
                    b.push(json!({
                        "type": "tool_use",
                        "id": tc.call_id,
                        "name": tc.name,
                        "input": tc.arguments,
                    }));
                }
                if b.is_empty() {
                    b.push(json!({ "type": "text", "text": "..." }));
                }
                ("assistant", b)
            }
            Role::Tool => {
                let content_val = if let Some(img_path) = &m.image_path {
                    if let Ok(bytes) = fs::read(img_path) {
                        let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                        let mime = infer_image_mime(img_path);
                        json!([
                            { "type": "text", "text": m.content },
                            { "type": "image", "source": { "type": "base64", "media_type": mime, "data": b64 } }
                        ])
                    } else {
                        json!(m.content)
                    }
                } else {
                    json!(m.content)
                };
                let b = vec![json!({
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id.clone().unwrap_or_default(),
                    "content": content_val,
                })];
                ("user", b)
            }
        };

        if let Some(prev) = anth_msgs.last_mut() {
            if prev["role"].as_str() == Some(wire_role) {
                if let Some(prev_arr) = prev["content"].as_array_mut() {
                    prev_arr.append(&mut blocks);
                    continue;
                }
            }
        }
        anth_msgs.push(json!({ "role": wire_role, "content": blocks }));
    }

    if let Some(last_msg) = anth_msgs.last_mut() {
        if last_msg["role"].as_str() == Some("user") {
            if let Some(arr) = last_msg["content"].as_array_mut() {
                if let Some(last_block) = arr.last_mut() {
                    last_block["cache_control"] = json!({"type": "ephemeral"});
                }
            }
        }
    }

    let mut body = json!({
        "model": model,
        "max_tokens": 8192,
        "messages": anth_msgs,
    });
    if !system_prompt.trim().is_empty() {
        body["system"] = json!([{
            "type": "text",
            "text": system_prompt,
            "cache_control": { "type": "ephemeral" }
        }]);
    }
    if !anth_tools.is_empty() {
        body["tools"] = Value::Array(anth_tools);
    }
    body
}

/// Builds Google Gemini `generateContent` request JSON, omitting `"tools"` when `tools_schema` is empty,
/// mapping `functionResponse.name` to `m.tool_name`, and attaching `inlineData` images when present.
pub fn build_gemini_payload(
    system_prompt: &str,
    tools_schema: &Value,
    messages: &[TurnMessage],
) -> Value {
    let mut contents: Vec<Value> = Vec::new();
    for m in messages {
        let (wire_role, mut parts) = match m.role {
            Role::User => {
                let mut p = vec![json!({ "text": m.content })];
                if let Some(img_path) = &m.image_path {
                    if let Ok(bytes) = fs::read(img_path) {
                        let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                        let mime = infer_image_mime(img_path);
                        p.push(json!({
                            "inlineData": { "mimeType": mime, "data": b64 }
                        }));
                    }
                }
                ("user", p)
            }
            Role::Assistant => {
                let mut p = Vec::new();
                if !m.content.is_empty() {
                    p.push(json!({ "text": m.content }));
                }
                for tc in &m.tool_calls {
                    let mut fc_part = json!({
                        "functionCall": { "name": tc.name, "args": tc.arguments }
                    });
                    if let Some((_, sig)) = tc.call_id.split_once("::tsig::") {
                        fc_part["thoughtSignature"] = json!(sig);
                    }
                    p.push(fc_part);
                }
                if p.is_empty() {
                    p.push(json!({ "text": "..." }));
                }
                ("model", p)
            }
            Role::Tool => {
                let fn_name = m
                    .tool_name
                    .clone()
                    .or_else(|| m.tool_call_id.clone())
                    .unwrap_or_else(|| "syscall".into());
                let mut p = vec![json!({
                    "functionResponse": {
                        "name": fn_name,
                        "response": { "output": m.content }
                    }
                })];
                if let Some(img_path) = &m.image_path {
                    if let Ok(bytes) = fs::read(img_path) {
                        let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                        let mime = infer_image_mime(img_path);
                        p.push(json!({
                            "inlineData": { "mimeType": mime, "data": b64 }
                        }));
                    }
                }
                ("user", p)
            }
        };

        if let Some(prev) = contents.last_mut() {
            if prev["role"].as_str() == Some(wire_role) {
                if let Some(prev_parts) = prev["parts"].as_array_mut() {
                    prev_parts.append(&mut parts);
                    continue;
                }
            }
        }
        contents.push(json!({ "role": wire_role, "parts": parts }));
    }

    let mut body = json!({
        "contents": contents,
    });
    if !system_prompt.trim().is_empty() {
        body["systemInstruction"] = json!({ "parts": [{ "text": system_prompt }] });
    }
    if let Some(arr) = tools_schema.as_array() {
        if !arr.is_empty() {
            body["tools"] = json!([{ "functionDeclarations": arr }]);
        }
    }
    body
}

/// Builds OpenAI `/chat/completions` request JSON, omitting `"tools"` when empty and supporting
/// multimodal `image_url` data URIs on both `Role::User` and `Role::Tool`.
pub fn build_openai_payload(
    model: &str,
    reasoning_effort: Option<&str>,
    prompt_cache_key: Option<&str>,
    system_prompt: &str,
    tools_schema: &Value,
    messages: &[TurnMessage],
) -> Value {
    let mut oai_tools = Vec::new();
    if let Some(arr) = tools_schema.as_array() {
        for t in arr {
            oai_tools.push(json!({
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                }
            }));
        }
    }

    let mut oai_msgs = Vec::new();
    if !system_prompt.trim().is_empty() {
        oai_msgs.push(json!({ "role": "system", "content": system_prompt }));
    }
    for m in messages {
        match m.role {
            Role::User => {
                if let Some(img_path) = &m.image_path {
                    if let Ok(bytes) = fs::read(img_path) {
                        let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                        let mime = infer_image_mime(img_path);
                        oai_msgs.push(json!({
                            "role": "user",
                            "content": [
                                { "type": "text", "text": m.content },
                                { "type": "image_url", "image_url": { "url": format!("data:{mime};base64,{b64}") } }
                            ]
                        }));
                        continue;
                    }
                }
                oai_msgs.push(json!({ "role": "user", "content": m.content }));
            }
            Role::Assistant => {
                let calls: Vec<Value> = m
                    .tool_calls
                    .iter()
                    .map(|tc| {
                        json!({
                            "id": tc.call_id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.arguments.to_string(),
                            }
                        })
                    })
                    .collect();
                let mut obj = json!({ "role": "assistant", "content": m.content });
                if !calls.is_empty() {
                    obj["tool_calls"] = Value::Array(calls);
                }
                oai_msgs.push(obj);
            }
            Role::Tool => {
                oai_msgs.push(json!({
                    "role": "tool",
                    "tool_call_id": m.tool_call_id.clone().unwrap_or_default(),
                    "content": m.content,
                }));
                if let Some(img_path) = &m.image_path {
                    if let Ok(bytes) = fs::read(img_path) {
                        let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                        let mime = infer_image_mime(img_path);
                        oai_msgs.push(json!({
                            "role": "user",
                            "content": [
                                { "type": "text", "text": "[CloneOS Visual Inspection Frame]" },
                                { "type": "image_url", "image_url": { "url": format!("data:{mime};base64,{b64}") } }
                            ]
                        }));
                    }
                }
            }
        }
    }

    let mut body = json!({
        "model": model,
        "messages": oai_msgs,
    });
    if !oai_tools.is_empty() {
        body["tools"] = Value::Array(oai_tools);
    }
    if let Some(effort) = reasoning_effort {
        body["reasoning_effort"] = json!(effort);
    }
    if let Some(key) = prompt_cache_key {
        body["prompt_cache_key"] = json!(key);
    }
    body
}

pub struct HttpFrontierProvider {
    vendor: Vendor,
    model: String,
    api_key: String,
    base_url: String,
    reasoning_effort: Option<String>,
    http: Client,
}

impl HttpFrontierProvider {
    pub fn from_env(model: impl Into<String>, reasoning_effort: Option<String>) -> Result<Self> {
        let model_str = model.into();
        let vendor = Vendor::infer(&model_str);
        let (api_key, base_url) = match vendor {
            Vendor::Anthropic => (
                std::env::var("ANTHROPIC_API_KEY")
                    .context("Missing ANTHROPIC_API_KEY for Claude model (tip: pass `anthropic/<model>` to route via OPENROUTER_API_KEY)")?,
                std::env::var("ANTHROPIC_BASE_URL")
                    .unwrap_or_else(|_| "https://api.anthropic.com".to_string()),
            ),
            Vendor::Gemini => (
                std::env::var("GEMINI_API_KEY")
                    .or_else(|_| std::env::var("GOOGLE_API_KEY"))
                    .context("Missing GEMINI_API_KEY / GOOGLE_API_KEY for Gemini model")?,
                std::env::var("GEMINI_BASE_URL")
                    .unwrap_or_else(|_| "https://generativelanguage.googleapis.com".to_string()),
            ),
            Vendor::OpenAiCompatible => {
                let explicit_base = std::env::var("OPENAI_BASE_URL").ok();
                if model_str.contains('/') && explicit_base.is_none() {
                    if let Ok(or_key) = std::env::var("OPENROUTER_API_KEY") {
                        (or_key, "https://openrouter.ai/api/v1".to_string())
                    } else {
                        (
                            std::env::var("OPENAI_API_KEY")
                                .context("Missing OPENROUTER_API_KEY / OPENAI_API_KEY")?,
                            "https://api.openai.com/v1".to_string(),
                        )
                    }
                } else if let Ok(oai_key) = std::env::var("OPENAI_API_KEY") {
                    (
                        oai_key,
                        explicit_base.unwrap_or_else(|| "https://api.openai.com/v1".to_string()),
                    )
                } else {
                    (
                        std::env::var("OPENROUTER_API_KEY")
                            .context("Missing OPENAI_API_KEY / OPENROUTER_API_KEY")?,
                        explicit_base.unwrap_or_else(|| "https://openrouter.ai/api/v1".to_string()),
                    )
                }
            }
        };

        let http = Client::builder()
            .timeout(Duration::from_secs(300))
            .pool_idle_timeout(Duration::from_secs(30))
            .build()?;

        Ok(Self {
            vendor,
            model: model_str,
            api_key,
            base_url,
            reasoning_effort,
            http,
        })
    }

    async fn post_json_with_retry(
        &self,
        url: &str,
        auth_header: (&str, String),
        extra_header: Option<(&str, &str)>,
        body: &Value,
        provider_label: &str,
    ) -> Result<Value> {
        let mut last_err = anyhow!("{provider_label} request failed");
        for attempt in 0..MAX_HTTP_ATTEMPTS {
            let mut req = self
                .http
                .post(url)
                .header(auth_header.0, &auth_header.1)
                .json(body);
            if let Some((hk, hv)) = extra_header {
                req = req.header(hk, hv);
            }

            match req.send().await {
                Ok(http_resp) => {
                    let status = http_resp.status();
                    if status.is_success() {
                        match http_resp.json().await {
                            Ok(val) => return Ok(val),
                            Err(decode_err)
                                if !decode_err.is_builder() && attempt + 1 < MAX_HTTP_ATTEMPTS =>
                            {
                                let delay = compute_retry_delay(attempt, None);
                                tokio::time::sleep(delay).await;
                                last_err = anyhow!(
                                    "Failed to decode {provider_label} JSON response (attempt {}/{MAX_HTTP_ATTEMPTS}): {decode_err}",
                                    attempt + 1
                                );
                                continue;
                            }
                            Err(decode_err) => {
                                return Err(decode_err).with_context(|| {
                                    format!("Failed to decode {provider_label} JSON response")
                                });
                            }
                        }
                    }
                    let retry_after = http_resp
                        .headers()
                        .get("retry-after")
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string);
                    let err_body = http_resp.text().await.unwrap_or_default();
                    let snippet: String = err_body.chars().take(400).collect();

                    if is_retryable_status(status) && attempt + 1 < MAX_HTTP_ATTEMPTS {
                        let delay = compute_retry_delay(attempt, retry_after.as_deref());
                        tokio::time::sleep(delay).await;
                        last_err = anyhow!(
                            "{provider_label} transient HTTP {status} (attempt {}/{MAX_HTTP_ATTEMPTS}): {snippet}",
                            attempt + 1
                        );
                        continue;
                    }
                    return Err(anyhow!(
                        "{provider_label} returned HTTP {status}: {snippet}"
                    ));
                }
                Err(e) => {
                    if !e.is_builder() && !e.is_redirect() && attempt + 1 < MAX_HTTP_ATTEMPTS {
                        let delay = compute_retry_delay(attempt, None);
                        tokio::time::sleep(delay).await;
                        last_err = anyhow!(
                            "{provider_label} transport error (attempt {}/{MAX_HTTP_ATTEMPTS}, status={:?}): {e}",
                            attempt + 1,
                            e.status()
                        );
                        continue;
                    }
                    return Err(anyhow!(
                        "{provider_label} transport error (status={:?}): {e}",
                        e.status()
                    ));
                }
            }
        }
        Err(last_err)
    }

    async fn complete_anthropic(
        &self,
        system_prompt: &str,
        tools_schema: &Value,
        messages: &[TurnMessage],
    ) -> Result<LlmResponse> {
        let body = build_anthropic_payload(&self.model, system_prompt, tools_schema, messages);
        let url = format!("{}/v1/messages", self.base_url.trim_end_matches('/'));
        let resp = self
            .post_json_with_retry(
                &url,
                ("x-api-key", self.api_key.clone()),
                Some(("anthropic-version", "2023-06-01")),
                &body,
                "Anthropic",
            )
            .await?;

        let mut text = String::new();
        let mut tool_calls = Vec::new();
        if let Some(arr) = resp["content"].as_array() {
            for item in arr {
                match item["type"].as_str() {
                    Some("text") => {
                        if let Some(t) = item["text"].as_str() {
                            text.push_str(t);
                        }
                    }
                    Some("tool_use") => {
                        tool_calls.push(SyscallInvocation {
                            call_id: item["id"].as_str().unwrap_or("call_0").to_string(),
                            name: item["name"].as_str().unwrap_or_default().to_string(),
                            arguments: item["input"].clone(),
                        });
                    }
                    _ => {}
                }
            }
        }

        let uncached = resp["usage"]["input_tokens"].as_u64().unwrap_or(0);
        let cache_read = resp["usage"]["cache_read_input_tokens"]
            .as_u64()
            .unwrap_or(0);
        let cache_write = resp["usage"]["cache_creation_input_tokens"]
            .as_u64()
            .unwrap_or(0);
        let output = resp["usage"]["output_tokens"].as_u64().unwrap_or(0);

        Ok(LlmResponse {
            text,
            tool_calls,
            usage: LlmUsage {
                input_tokens: uncached + cache_read + cache_write,
                cached_read_tokens: cache_read,
                cache_write_tokens: cache_write,
                output_tokens: output,
            },
        })
    }

    async fn complete_gemini(
        &self,
        system_prompt: &str,
        tools_schema: &Value,
        messages: &[TurnMessage],
    ) -> Result<LlmResponse> {
        let body = build_gemini_payload(system_prompt, tools_schema, messages);
        let url = format!(
            "{}/v1beta/models/{}:generateContent",
            self.base_url.trim_end_matches('/'),
            self.model
        );
        let resp = self
            .post_json_with_retry(
                &url,
                ("x-goog-api-key", self.api_key.clone()),
                None,
                &body,
                "Gemini",
            )
            .await?;

        let mut text = String::new();
        let mut tool_calls = Vec::new();
        if let Some(parts) = resp["candidates"][0]["content"]["parts"].as_array() {
            for (idx, p) in parts.iter().enumerate() {
                if let Some(t) = p["text"].as_str() {
                    text.push_str(t);
                }
                if let Some(fc) = p.get("functionCall") {
                    let name = fc["name"].as_str().unwrap_or_default().to_string();
                    let call_id =
                        if let Some(sig) = p.get("thoughtSignature").and_then(Value::as_str) {
                            format!("{name}_{idx}::tsig::{sig}")
                        } else {
                            format!("{name}_{idx}")
                        };
                    tool_calls.push(SyscallInvocation {
                        call_id,
                        name,
                        arguments: fc["args"].clone(),
                    });
                }
            }
        }

        let input_tokens = resp["usageMetadata"]["promptTokenCount"]
            .as_u64()
            .unwrap_or(0);
        let cached_read = resp["usageMetadata"]["cachedContentTokenCount"]
            .as_u64()
            .unwrap_or(0);
        let output_tokens = resp["usageMetadata"]["candidatesTokenCount"]
            .as_u64()
            .unwrap_or(0);

        Ok(LlmResponse {
            text,
            tool_calls,
            usage: LlmUsage {
                input_tokens,
                cached_read_tokens: cached_read,
                cache_write_tokens: 0,
                output_tokens,
            },
        })
    }

    async fn complete_openai(
        &self,
        system_prompt: &str,
        tools_schema: &Value,
        messages: &[TurnMessage],
    ) -> Result<LlmResponse> {
        let cache_key = if self.base_url.contains("api.openai.com") {
            let h = compute_prefix_sha256(system_prompt, tools_schema);
            Some(format!("cloneos-l1-{}", &h[..16]))
        } else {
            None
        };
        let body = build_openai_payload(
            &self.model,
            self.reasoning_effort.as_deref(),
            cache_key.as_deref(),
            system_prompt,
            tools_schema,
            messages,
        );
        let url = format!("{}/chat/completions", self.base_url.trim_end_matches('/'));
        let resp = self
            .post_json_with_retry(
                &url,
                ("Authorization", format!("Bearer {}", self.api_key)),
                None,
                &body,
                "OpenAI",
            )
            .await?;

        let msg = &resp["choices"][0]["message"];
        let text = msg["content"].as_str().unwrap_or_default().to_string();
        let mut tool_calls = Vec::new();
        if let Some(arr) = msg["tool_calls"].as_array() {
            for tc in arr {
                let args_str = tc["function"]["arguments"].as_str().unwrap_or("{}");
                let args: Value = serde_json::from_str(args_str).unwrap_or_else(|_| json!({}));
                tool_calls.push(SyscallInvocation {
                    call_id: tc["id"].as_str().unwrap_or("call_0").to_string(),
                    name: tc["function"]["name"]
                        .as_str()
                        .unwrap_or_default()
                        .to_string(),
                    arguments: args,
                });
            }
        }

        let input_tokens = resp["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
        let cached_read = resp["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or(0);
        let output_tokens = resp["usage"]["completion_tokens"].as_u64().unwrap_or(0);

        Ok(LlmResponse {
            text,
            tool_calls,
            usage: LlmUsage {
                input_tokens,
                cached_read_tokens: cached_read,
                cache_write_tokens: 0,
                output_tokens,
            },
        })
    }
}

#[async_trait]
impl LlmProvider for HttpFrontierProvider {
    fn model_name(&self) -> &str {
        &self.model
    }

    async fn complete(
        &self,
        system_prompt: &str,
        tools_schema: &Value,
        messages: &[TurnMessage],
    ) -> Result<LlmResponse> {
        match self.vendor {
            Vendor::Anthropic => {
                self.complete_anthropic(system_prompt, tools_schema, messages)
                    .await
            }
            Vendor::Gemini => {
                self.complete_gemini(system_prompt, tools_schema, messages)
                    .await
            }
            Vendor::OpenAiCompatible => {
                self.complete_openai(system_prompt, tools_schema, messages)
                    .await
            }
        }
    }
}

/// Deterministic scripted provider for offline integration tests, CI, and dry-run demos.
pub struct ScriptedProvider {
    model: String,
    queue: Mutex<VecDeque<LlmResponse>>,
}

impl ScriptedProvider {
    pub fn new(model: impl Into<String>, responses: Vec<LlmResponse>) -> Self {
        Self {
            model: model.into(),
            queue: Mutex::new(responses.into()),
        }
    }
}

#[async_trait]
impl LlmProvider for ScriptedProvider {
    fn model_name(&self) -> &str {
        &self.model
    }

    async fn complete(
        &self,
        _system_prompt: &str,
        _tools_schema: &Value,
        _messages: &[TurnMessage],
    ) -> Result<LlmResponse> {
        self.queue
            .lock()
            .pop_front()
            .ok_or_else(|| anyhow!("ScriptedProvider response queue exhausted"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cloneos_mmu::canonical_syscall_schemas;
    use tempfile::tempdir;

    #[test]
    fn gemini_payload_uses_declared_tool_name_coalesces_parts_and_omits_empty_tools() {
        let msgs = vec![
            TurnMessage::user("Inspect BAM and VCF."),
            TurnMessage::assistant(
                "",
                vec![
                    SyscallInvocation {
                        call_id: "sys_inspect_0".into(),
                        name: "sys_inspect".into(),
                        arguments: json!({"path": "a.bam"}),
                    },
                    SyscallInvocation {
                        call_id: "sys_inspect_1".into(),
                        name: "sys_inspect".into(),
                        arguments: json!({"path": "b.vcf"}),
                    },
                ],
            ),
            TurnMessage::tool_result("sys_inspect_0", "sys_inspect", "{\"format\":\"BAM\"}"),
            TurnMessage::tool_result("sys_inspect_1", "sys_inspect", "{\"format\":\"VCF\"}"),
        ];

        let payload = build_gemini_payload("System", &canonical_syscall_schemas(), &msgs);
        let contents = payload["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 3);
        assert_eq!(
            contents[2]["parts"][0]["functionResponse"]["name"].as_str(),
            Some("sys_inspect")
        );

        // BlindAuditor / Rubric Judge call with `&json!([])` MUST omit `"tools"` completely!
        let judge_payload =
            build_gemini_payload("Judge", &json!([]), &[TurnMessage::user("Grade")]);
        assert!(judge_payload.get("tools").is_none());
    }

    #[test]
    fn anthropic_payload_coalesces_sawtooth_checkpoint_and_parallel_tools_alternating_roles() {
        let msgs = vec![
            TurnMessage::user("Original task brief."),
            TurnMessage::user("[CloneOS Sawtooth MMU Compaction Checkpoint #1]"),
            TurnMessage::assistant(
                "Running two syscalls",
                vec![
                    SyscallInvocation {
                        call_id: "c1".into(),
                        name: "sys_inspect".into(),
                        arguments: json!({"path": "x.tsv"}),
                    },
                    SyscallInvocation {
                        call_id: "c2".into(),
                        name: "sys_exec".into(),
                        arguments: json!({"command": "ls"}),
                    },
                ],
            ),
            TurnMessage::tool_result("c1", "sys_inspect", "TSV ok"),
            TurnMessage::tool_result("c2", "sys_exec", "ls ok"),
        ];

        let payload = build_anthropic_payload(
            "claude-sonnet-5-5",
            "System",
            &canonical_syscall_schemas(),
            &msgs,
        );
        let wire_msgs = payload["messages"].as_array().unwrap();
        assert_eq!(wire_msgs.len(), 3);
        assert_eq!(wire_msgs[0]["role"].as_str(), Some("user"));
        assert_eq!(wire_msgs[1]["role"].as_str(), Some("assistant"));
        assert_eq!(wire_msgs[2]["role"].as_str(), Some("user"));
    }

    #[test]
    fn openai_and_retry_helpers_handle_images_openrouter_slugs_and_429_headers() {
        let dir = tempdir().unwrap();
        let img = dir.path().join("gel.png");
        fs::write(&img, b"\x89PNG\r\n\x1a\nfake").unwrap();

        let msgs = vec![TurnMessage::user_with_image("Read lane 3", &img)];
        let payload = build_openai_payload(
            "gpt-6.2-sol",
            Some("high"),
            Some("cloneos-l1-testkey"),
            "System",
            &canonical_syscall_schemas(),
            &msgs,
        );
        assert_eq!(
            payload["prompt_cache_key"].as_str(),
            Some("cloneos-l1-testkey")
        );
        let payload_no_key = build_openai_payload(
            "gpt-6.2-sol",
            Some("high"),
            None,
            "System",
            &canonical_syscall_schemas(),
            &msgs,
        );
        assert!(payload_no_key.get("prompt_cache_key").is_none());
        let content = payload["messages"][1]["content"].as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert!(content[1]["image_url"]["url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,"));

        assert_eq!(
            Vendor::infer("anthropic/claude-sonnet-4.6"),
            Vendor::OpenAiCompatible
        );
        assert!(is_retryable_status(StatusCode::TOO_MANY_REQUESTS));
        assert!(!is_retryable_status(StatusCode::BAD_REQUEST));
        assert_eq!(compute_retry_delay(0, Some("7")), Duration::from_secs(7));
    }
}
