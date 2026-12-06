//! AI（LLM 视觉）兜底：兼容 OpenAI / Anthropic / Google / Ollama。

use std::collections::HashSet;

use anyhow::{anyhow, Result};
use reqwest::blocking::Client;
use serde_json::{json, Value};

use crate::config::config;
use crate::image::base64_to_media_type;

pub struct AiService;

impl AiService {
    pub fn new() -> Self {
        Self
    }

    fn prompt(ranges: Option<&HashSet<char>>) -> String {
        let allowed = match ranges {
            Some(set) if !set.is_empty() => set
                .iter()
                .map(|c| format!("\"{c}\""))
                .collect::<Vec<_>>()
                .join(", "),
            _ => String::new(),
        };
        if allowed.is_empty() {
            "提取文字".to_string()
        } else {
            format!("提取文字，仅允许使用以下字符：{allowed}。")
        }
    }

    /// 视觉 OCR，返回模型原始文本。
    pub fn ocr_text(&self, bg_base64: &str, ranges: Option<&HashSet<char>>) -> Result<String> {
        let conf = config();
        if conf.ai.base_url.trim().is_empty() {
            return Err(anyhow!("Invalid LLM options - baseURL must be a valid URL"));
        }
        if conf.ai.ocr_model.trim().is_empty() {
            return Err(anyhow!("Invalid LLM options - model is required"));
        }

        let media_type = base64_to_media_type(bg_base64)?;
        let data = bg_base64
            .split_once(";base64,")
            .map(|(_, d)| d.to_string())
            .ok_or_else(|| anyhow!("无效的 base64 数据"))?;

        let prompt = Self::prompt(ranges);
        // 对齐原版：AI_BASE_URL 原样交给各 SDK（不做 /v1 补全，路径由各 provider 决定）
        let base = conf.ai.base_url.trim().to_string();

        let client = Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .map_err(|_| anyhow!("LLM request failed"))?;

        let model = &conf.ai.ocr_model;

        let (url, body, headers): (String, Value, Vec<(String, String)>) = match conf.ai.ai_type.as_str() {
            "anthropic" => (
                format!("{base}/messages"),
                json!({
                    "model": model,
                    "max_tokens": 4096,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}
                        ]
                    }]
                }),
                vec![
                    ("x-api-key".into(), conf.ai.api_key.clone()),
                    ("anthropic-version".into(), "2023-06-01".into()),
                ],
            ),
            "google" => (
                format!("{base}/models/{model}:generateContent"),
                json!({
                    "contents": [{
                        "parts": [
                            {"text": prompt},
                            {"inline_data": {"mime_type": media_type, "data": data}}
                        ]
                    }]
                }),
                vec![("x-goog-api-key".into(), conf.ai.api_key.clone())],
            ),
            "ollama" => (
                format!("{base}/chat"),
                json!({
                    "model": model,
                    "stream": false,
                    "messages": [{
                        "role": "user",
                        "content": prompt,
                        "images": [data]
                    }]
                }),
                vec![],
            ),
            "openai-response" => (
                format!("{base}/responses"),
                json!({
                    "model": model,
                    "input": [{
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": prompt},
                            {"type": "input_image", "image_url": bg_base64}
                        ]
                    }]
                }),
                vec![("Authorization".into(), format!("Bearer {}", conf.ai.api_key))],
            ),
            _ => (
                format!("{base}/chat/completions"),
                json!({
                    "model": model,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": bg_base64}}
                        ]
                    }]
                }),
                vec![("Authorization".into(), format!("Bearer {}", conf.ai.api_key))],
            ),
        };

        let mut req = client.post(&url).json(&body);
        for (k, v) in headers {
            req = req.header(k, v);
        }

        let resp = req.send().map_err(|_| anyhow!("LLM request failed"))?;
        let status = resp.status();
        let text = resp.text().unwrap_or_default();

        if !status.is_success() {
            return Err(anyhow!("LLM request failed"));
        }

        let value: Value = serde_json::from_str(&text).map_err(|_| anyhow!("LLM request failed"))?;

        let content = match conf.ai.ai_type.as_str() {
            "anthropic" => value["content"][0]["text"].as_str().map(|s| s.to_string()),
            "google" => value["candidates"][0]["content"]["parts"][0]["text"]
                .as_str()
                .map(|s| s.to_string()),
            "ollama" => value["message"]["content"].as_str().map(|s| s.to_string()),
            "openai-response" => value["output_text"]
                .as_str()
                .map(|s| s.to_string())
                .or_else(|| {
                    value["output"]
                        .as_array()
                        .and_then(|arr| arr.first())
                        .and_then(|o| o["content"].as_array())
                        .and_then(|arr| arr.first())
                        .and_then(|c| c["text"].as_str())
                        .map(|s| s.to_string())
                }),
            _ => value["choices"][0]["message"]["content"]
                .as_str()
                .map(|s| s.to_string()),
        };

        content.ok_or_else(|| anyhow!("LLM request failed"))
    }
}
