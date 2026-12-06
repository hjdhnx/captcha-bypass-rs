//! MCP (Model Context Protocol) server over stdio.
//!
//! 对齐原版 `packages/mcp`：作为「代理」通过 HTTP 调用一个运行中的
//! captcha-bypass 服务，自身不做模型推理。协议层（initialize / tools/list /
//! 工具名 / 入参 schema / 错误格式 / 环境变量）逐字对齐原版实测输出。
//!
//! 差异：原版 executor 把参数展开进 axios config 的顶层未知字段且默认 GET，
//! 实测发出的是 `GET /captcha/ocr`（无 body、无 query），四个识别工具不可用。
//! 这里按服务端真实 API 修正为 `POST /captcha/*` + JSON body，仅 `health`
//! 保持 GET。详见 README「与原版 MCP 的差异」。

use anyhow::Result;
use reqwest::blocking::Client;
use serde_json::{json, Map, Value};
use std::io::{self, BufRead, Write};
use std::time::Duration;

const SERVER_NAME: &str = "captcha-bypass";
const SERVER_VERSION: &str = "1.1.2";
const PROTOCOL_VERSION: &str = "2025-06-18";
const DEFAULT_BASE_URL: &str = "127.0.0.1:7788";
const DEFAULT_TIMEOUT_MS: u64 = 120_000;

pub struct Config {
    base_url: String,
    token: String,
    timeout: Duration,
}

/// 对齐原版 config.ts 的 normalize：trim + 空/undefined/null 归一到默认。
fn normalize(v: Option<String>) -> Option<String> {
    let s = v?;
    let t = s.trim();
    if t.is_empty() || t == "undefined" || t == "null" {
        None
    } else {
        Some(t.to_string())
    }
}

impl Config {
    /// CLI 参数优先，其次环境变量 `BASE_URL` / `TOKEN` / `TIMEOUT`，最后默认值。
    pub fn load(base_url: Option<String>, token: Option<String>, timeout_ms: Option<u64>) -> Self {
        let raw = normalize(base_url)
            .or_else(|| normalize(std::env::var("BASE_URL").ok()))
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_string());
        // 原版默认地址不带协议，axios 会当成相对路径而失败；这里补齐 http://，
        // 与 manifest.json 的 mcp_config 保持一致。
        let raw = raw.trim_end_matches('/');
        let base_url = if raw.contains("://") {
            raw.to_string()
        } else {
            format!("http://{raw}")
        };

        let token = normalize(token)
            .or_else(|| normalize(std::env::var("TOKEN").ok()))
            .unwrap_or_default();

        let timeout = timeout_ms
            .or_else(|| normalize(std::env::var("TIMEOUT").ok()).and_then(|s| s.parse::<u64>().ok()))
            .unwrap_or(DEFAULT_TIMEOUT_MS)
            .max(1);

        Self {
            base_url,
            token,
            timeout: Duration::from_millis(timeout),
        }
    }
}

struct Tool {
    name: &'static str,
    title: &'static str,
    description: &'static str,
    schema: Value,
    path: &'static str,
    /// true = POST + JSON body；false = GET /health
    post: bool,
    required: &'static [&'static str],
    defaults: Value,
}

fn tool_defs() -> Vec<Tool> {
    vec![
        Tool {
            name: "detect",
            title: "Detect Captcha",
            description: "Detect objects in captcha images using YOLO-style target detection, or match thumb objects to a background using Hungarian algorithm. Returns an array of {target, coordinate} where target is a base64 cropped image of each detected object.",
            schema: json!({
                "type": "object",
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "properties": {
                    "type": {"type": "string", "enum": ["detect", "match"], "description": "'detect' for single-image detection, 'match' for two-image Hungarian matching"},
                    "bg": {"type": "string", "minLength": 1, "description": "The image to detect objects in, or the background/candidate image for matching"},
                    "thumb": {"description": "The reference image for matching (required for type=match)", "type": "string", "minLength": 1}
                },
                "required": ["type", "bg"]
            }),
            path: "/captcha/detect",
            post: true,
            required: &["type", "bg"],
            defaults: json!({}),
        },
        Tool {
            name: "ocr",
            title: "OCR Captcha",
            description: "Recognize text or math formula from captcha images. Use action parameter (optional, defaults to \"onnx\") to select engine: \"onnx\" (local ONNX model, fast) or \"ai\" (LLM vision API, higher accuracy for complex captchas).",
            schema: json!({
                "type": "object",
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "properties": {
                    "type": {"type": "string", "enum": ["text", "math"], "description": "Recognition type: 'text' for character recognition, 'math' for math formula recognition"},
                    "action": {"default": "onnx", "description": "Recognition engine: 'onnx' uses local ONNX model (default, fast), 'ai' uses LLM vision API for text extraction (higher accuracy for complex captchas)", "type": "string", "enum": ["ai", "onnx"]},
                    "bg": {"type": "string", "minLength": 1, "description": "Image as base64 string (with or without data URI prefix) or image URL"},
                    "range": {"description": "Optional character set filter, e.g. '0123456789' to only recognize digits, '0123456789+-*/' for math captcha", "type": "string"}
                },
                "required": ["type", "bg"]
            }),
            path: "/captcha/ocr",
            post: true,
            required: &["type", "bg"],
            defaults: json!({"action": "onnx"}),
        },
        Tool {
            name: "rotate",
            title: "Rotate Captcha",
            description: "Detect rotation angle of captcha images. Supports single image rotation detection and double image comparison (nox/tiktok).",
            schema: json!({
                "type": "object",
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "properties": {
                    "type": {"type": "string", "enum": ["single", "nox", "tiktok"], "description": "Detection type: 'single' for single image rotation, 'nox' for two-image comparison, 'tiktok' for TikTok-style rotation"},
                    "bg": {"type": "string", "minLength": 1, "description": "The image to rotate as base64 string or URL (for single), or the background/reference image (for nox/tiktok)"},
                    "thumb": {"description": "The foreground/rotated image as base64 string or URL (required for nox and tiktok types)", "type": "string", "minLength": 1}
                },
                "required": ["type", "bg"]
            }),
            path: "/captcha/rotate",
            post: true,
            required: &["type", "bg"],
            defaults: json!({}),
        },
        Tool {
            name: "slide",
            title: "Slide Captcha",
            description: "Match slider captcha position by comparing slider image with background image. Returns the x,y coordinates of the best match.",
            schema: json!({
                "type": "object",
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "properties": {
                    "type": {"type": "string", "enum": ["match", "compare"], "description": "Match type: 'match' for template matching (Canny + TM), 'compare' for difference comparison"},
                    "bg": {"type": "string", "minLength": 1, "description": "The background image as base64 string or URL"},
                    "thumb": {"type": "string", "minLength": 1, "description": "The slider/thumb image as base64 string or URL"}
                },
                "required": ["type", "bg", "thumb"]
            }),
            path: "/captcha/slide",
            post: true,
            required: &["type", "bg", "thumb"],
            defaults: json!({}),
        },
        Tool {
            name: "health",
            title: "Health Check",
            description: "Check the remote captcha-bypass service health. Returns service name, version, homepage and server timestamp if the service is reachable.",
            schema: json!({
                "type": "object",
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "properties": {}
            }),
            path: "/health",
            post: false,
            required: &[],
            defaults: json!({}),
        },
    ]
}

fn list_tools() -> Value {
    let tools: Vec<Value> = tool_defs()
        .iter()
        .map(|t| {
            json!({
                "name": t.name,
                "title": t.title,
                "description": t.description,
                "inputSchema": t.schema.clone(),
                "annotations": {"readOnlyHint": true}
            })
        })
        .collect();
    json!({ "tools": tools })
}

fn kind_of(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// 对齐 zod 的校验结果：填充 default、剔除未知字段、required/类型/enum/minLength 检查。
fn validate(tool: &Tool, args: &Value) -> Result<Value, String> {
    let mut out = Map::new();
    if let Some(def) = tool.defaults.as_object() {
        for (k, v) in def {
            out.insert(k.clone(), v.clone());
        }
    }
    let obj = args.as_object().cloned().unwrap_or_default();
    let props = tool.schema.get("properties").and_then(|p| p.as_object());

    if let Some(props) = props {
        for (key, spec) in props {
            match obj.get(key) {
                Some(v) => {
                    if spec.get("type").and_then(|t| t.as_str()) == Some("string") {
                        let s = v.as_str().ok_or_else(|| {
                            format!(
                                "Input validation error: Invalid arguments for tool {}: {}: Invalid input: expected string, received {}",
                                tool.name, key, kind_of(v)
                            )
                        })?;
                        let min = spec.get("minLength").and_then(|m| m.as_u64()).unwrap_or(0);
                        if (s.len() as u64) < min {
                            return Err(format!(
                                "Input validation error: Invalid arguments for tool {}: {}: Too small: expected string to have >={} characters",
                                tool.name, key, min
                            ));
                        }
                        if let Some(en) = spec.get("enum").and_then(|e| e.as_array()) {
                            if !en.iter().any(|e| e.as_str() == Some(s)) {
                                let opts = en
                                    .iter()
                                    .filter_map(|e| e.as_str())
                                    .map(|s| format!("\"{s}\""))
                                    .collect::<Vec<_>>()
                                    .join("|");
                                return Err(format!(
                                    "Input validation error: Invalid arguments for tool {}: {}: Invalid option: expected one of {}",
                                    tool.name, key, opts
                                ));
                            }
                        }
                    }
                    out.insert(key.clone(), v.clone());
                }
                None if tool.required.contains(&key.as_str()) => {
                    return Err(format!(
                        "Input validation error: Invalid arguments for tool {}: {}: Invalid input: expected string, received undefined",
                        tool.name, key
                    ));
                }
                None => {}
            }
        }
    }
    Ok(Value::Object(out))
}

/// 转发到远端 HTTP 服务，取 `code === 0` 响应中的 `data`。
fn execute(client: &Client, cfg: &Config, tool: &Tool, args: &Value) -> Result<Value, String> {
    let url = format!("{}{}", cfg.base_url, tool.path);
    let mut req = if tool.post {
        client.post(&url).json(args)
    } else {
        client.get(&url)
    };
    if !cfg.token.is_empty() {
        req = req.header("Authorization", format!("Bearer {}", cfg.token));
    }

    let resp = req.send().map_err(|e| format!("请求失败: {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        return Err(format!(
            "请求失败: Request failed with status code {}",
            status.as_u16()
        ));
    }

    let payload: Value = resp.json().map_err(|e| format!("请求失败: {e}"))?;
    if payload.get("code").and_then(|c| c.as_i64()).unwrap_or(-1) != 0 {
        let msg = payload
            .get("msg")
            .and_then(|m| m.as_str())
            .unwrap_or("请求失败");
        return Err(msg.to_string());
    }
    Ok(payload.get("data").cloned().unwrap_or(Value::Null))
}

fn call_tool(client: &Client, cfg: &Config, params: &Value) -> Value {
    let name = params.get("name").and_then(|n| n.as_str()).unwrap_or("");
    let tool = tool_defs().into_iter().find(|t| t.name == name);
    let Some(tool) = tool else {
        return json!({
            "error": {"code": -32602, "message": format!("Tool {name} not found")}
        });
    };

    let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
    let validated = match validate(&tool, &args) {
        Ok(v) => v,
        Err(msg) => {
            return json!({
                "content": [{"type": "text", "text": msg}],
                "isError": true
            })
        }
    };

    match execute(client, cfg, &tool, &validated) {
        Ok(data) => {
            let text = serde_json::to_string_pretty(&data).unwrap_or_else(|_| "null".to_string());
            json!({ "content": [{"type": "text", "text": text}] })
        }
        Err(msg) => json!({
            "content": [{"type": "text", "text": msg}],
            "isError": true
        }),
    }
}

fn handle(msg: &Value, cfg: &Config, client: &Client) -> Option<Value> {
    // 通知类消息（无 id）不响应
    let id = msg.get("id")?.clone();
    let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

    let result: Result<Value, (i64, String)> = match method {
        "initialize" => {
            let requested = params
                .get("protocolVersion")
                .and_then(|v| v.as_str())
                .unwrap_or(PROTOCOL_VERSION);
            let version = if matches!(
                requested,
                "2025-06-18" | "2025-03-26" | "2024-11-05" | "2024-10-07"
            ) {
                requested
            } else {
                PROTOCOL_VERSION
            };
            Ok(json!({
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": true}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION}
            }))
        }
        "ping" => Ok(json!({})),
        "tools/list" => Ok(list_tools()),
        "tools/call" => {
            let tool_result = call_tool(client, cfg, &params);
            // 未知工具返回 JSON-RPC error，其余返回 CallToolResult
            if tool_result.get("error").is_some() {
                let e = &tool_result["error"];
                Err((
                    e["code"].as_i64().unwrap_or(-32602),
                    e["message"].as_str().unwrap_or("Tool not found").to_string(),
                ))
            } else {
                Ok(tool_result)
            }
        }
        // 原版仅声明 tools capability，其余方法 SDK 统一返回 Method not found
        _ => Err((-32601, "Method not found".to_string())),
    };

    Some(match result {
        Ok(r) => json!({"result": r, "jsonrpc": "2.0", "id": id}),
        Err((code, message)) => {
            json!({"error": {"code": code, "message": message}, "jsonrpc": "2.0", "id": id})
        }
    })
}

/// 启动 stdio MCP server。日志一律走 stderr，stdout 只允许 JSON-RPC 消息。
pub fn run(base_url: Option<String>, token: Option<String>, timeout_ms: Option<u64>) -> Result<()> {
    let cfg = Config::load(base_url, token, timeout_ms);
    let client = Client::builder().timeout(cfg.timeout).build()?;

    eprintln!(
        "[mcp] {SERVER_NAME} v{SERVER_VERSION} -> {} (timeout {}ms, auth {})",
        cfg.base_url,
        cfg.timeout.as_millis(),
        if cfg.token.is_empty() { "off" } else { "on" }
    );

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        let msg: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(_) => {
                writeln!(
                    out,
                    "{}",
                    json!({"jsonrpc": "2.0", "id": Value::Null, "error": {"code": -32700, "message": "Parse error"}})
                )?;
                out.flush()?;
                continue;
            }
        };

        if let Some(resp) = handle(&msg, &cfg, &client) {
            writeln!(out, "{}", serde_json::to_string(&resp)?)?;
            out.flush()?;
        }
    }
    Ok(())
}
