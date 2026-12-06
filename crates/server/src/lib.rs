//! HTTP 服务（axum），路由与响应结构对齐原 Elysia 实现。

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;
use axum::extract::{Path, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Value};

use captcha_core::api::{self, DetectInput, OcrInput, RotateInput, SlideInput};
use captcha_core::config::{config, resolve_path};
use captcha_core::image::{b64_from_bytes, is_image_mime};
use captcha_core::response::{get_health, APP_DESC, APP_NAME, APP_VERSION};

pub struct AppState {
    auth_keys: Vec<String>,
    openapi_enable: bool,
}

/// 统一 JSON 响应。
fn json_response(status: StatusCode, value: Value) -> Response {
    let body = serde_json::to_vec(&value).unwrap_or_else(|_| b"{}".to_vec());
    (status, [(header::CONTENT_TYPE, "application/json")], body).into_response()
}

/// 成功响应：`{ code, data, msg }`（键序对齐 Elysia 的 schema 序列化）。
fn ok_response<T: serde::Serialize>(data: T) -> Response {
    let data = serde_json::to_value(data).unwrap_or(Value::Null);
    json_response(StatusCode::OK, json!({"code": 0, "data": data, "msg": "success"}))
}

/// 业务失败（HTTP 200）：`{ code, data, msg }`。
fn fail_response<T: serde::Serialize>(status: StatusCode, msg: impl Into<String>) -> Response {
    json_response(
        status,
        json!({"code": -1, "data": Value::Null, "msg": msg.into()}),
    )
}

/// 框架级错误（400/401/404/500）：`{ code, msg, data }`。
fn error_response(status: StatusCode, msg: impl Into<String>) -> Response {
    json_response(
        status,
        json!({"code": -1, "msg": msg.into(), "data": Value::Null}),
    )
}

/// 请求参数：文本字段 + 图片字段（统一转成 base64 data URI）。
#[derive(Default)]
struct Params {
    values: HashMap<String, String>,
}

const VALIDATION_MSG: &str = "请求参数校验失败";

impl Params {
    fn get(&self, key: &str) -> Option<&str> {
        self.values.get(key).map(|s| s.as_str())
    }

    fn require(&self, key: &str) -> Result<&str, String> {
        match self.values.get(key) {
            Some(v) if !v.is_empty() => Ok(v.as_str()),
            _ => Err(VALIDATION_MSG.to_string()),
        }
    }

    fn enum_field(&self, key: &str, allowed: &[&str]) -> Result<String, String> {
        let v = self.require(key)?;
        if allowed.contains(&v) {
            Ok(v.to_string())
        } else {
            Err(VALIDATION_MSG.to_string())
        }
    }
}

/// 请求体解析：JSON 与 multipart/form-data 两种形态（图片字段统一转 base64 data URI）。
impl<S: Send + Sync> axum::extract::FromRequest<S> for Params {
    type Rejection = Response;

    async fn from_request(
        req: axum::extract::Request,
        state: &S,
    ) -> Result<Self, Self::Rejection> {
        let content_type = req
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_lowercase();

        let mut params = Params::default();

        if content_type.starts_with("application/json") {
            let bytes = axum::body::to_bytes(req.into_body(), 10 * 1024 * 1024)
                .await
                .map_err(|_| error_response(StatusCode::BAD_REQUEST, "请求参数解析失败"))?;
            let value: Value = serde_json::from_slice(&bytes)
                .map_err(|_| error_response(StatusCode::BAD_REQUEST, "请求参数解析失败"))?;
            let obj = value.as_object().ok_or_else(|| {
                error_response(StatusCode::BAD_REQUEST, "请求参数校验失败")
            })?;
            for (k, v) in obj {
                match v {
                    Value::String(s) => {
                        params.values.insert(k.clone(), s.clone());
                    }
                    Value::Number(n) => {
                        params.values.insert(k.clone(), n.to_string());
                    }
                    Value::Bool(b) => {
                        params.values.insert(k.clone(), b.to_string());
                    }
                    Value::Null => {}
                    _ => return Err(error_response(StatusCode::BAD_REQUEST, "请求参数校验失败")),
                }
            }
            return Ok(params);
        }

        if content_type.starts_with("multipart/form-data") {
            let mut multipart = axum::extract::Multipart::from_request(req, state)
                .await
                .map_err(|_| error_response(StatusCode::BAD_REQUEST, "请求参数解析失败"))?;

            loop {
                let field = match multipart.next_field().await {
                    Ok(Some(f)) => f,
                    Ok(None) => break,
                    Err(err) => {
                        eprintln!("[multipart] {err}");
                        return Err(error_response(StatusCode::BAD_REQUEST, "请求参数解析失败"));
                    }
                };

                let name = match field.name() {
                    Some(n) => n.to_string(),
                    None => continue,
                };
                let file_name = field.file_name().map(|s| s.to_string());
                let mime = field.content_type().map(|m| m.to_string());
                let data = field.bytes().await.map_err(|err| {
                    eprintln!("[multipart-field] {err}");
                    error_response(StatusCode::BAD_REQUEST, "请求参数解析失败")
                })?;

                if file_name.is_some() || mime.as_deref().map(is_image_mime).unwrap_or(false) {
                    let mime = mime.unwrap_or_else(|| "application/octet-stream".to_string());
                    if !is_image_mime(&mime) {
                        return Err(error_response(StatusCode::BAD_REQUEST, "请求参数校验失败"));
                    }
                    params
                        .values
                        .insert(name, format!("data:{mime};base64,{}", b64_from_bytes(&data)));
                } else {
                    params
                        .values
                        .insert(name, String::from_utf8_lossy(&data).to_string());
                }
            }
            return Ok(params);
        }

        Err(error_response(StatusCode::BAD_REQUEST, "请求参数校验失败"))
    }
}

fn check_auth(state: &AppState, headers: &HeaderMap) -> Result<(), Response> {
    if state.auth_keys.is_empty() {
        return Ok(());
    }
    let token = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .map(|s| s.to_string());

    if let Some(token) = token {
        if state
            .auth_keys
            .iter()
            .any(|k| constant_time_eq(k.as_bytes(), token.as_bytes()))
        {
            return Ok(());
        }
    }

    Err(error_response(StatusCode::UNAUTHORIZED, "认证失败"))
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..a.len() {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

async fn health_handler() -> Response {
    ok_response(get_health())
}

async fn captcha_handler(
    State(state): State<Arc<AppState>>,
    Path(kind): Path<String>,
    headers: HeaderMap,
    params: Params,
) -> Response {
    if let Err(resp) = check_auth(&state, &headers) {
        return resp;
    }

    let result = tokio::task::spawn_blocking(move || solve_blocking(&kind, params)).await;

    match result {
        Ok(Ok(value)) => {
            json_response(StatusCode::OK, json!({"code": 0, "data": value, "msg": "success"}))
        }
        Ok(Err(msg)) => {
            if msg == VALIDATION_MSG || msg.starts_with("400:") {
                error_response(StatusCode::BAD_REQUEST, VALIDATION_MSG)
            } else {
                fail_response::<Value>(StatusCode::OK, msg)
            }
        }
        Err(err) => {
            eprintln!("{err}");
            error_response(StatusCode::INTERNAL_SERVER_ERROR, "服务器内部错误")
        }
    }
}

fn solve_blocking(kind: &str, params: Params) -> Result<Value, String> {
    match kind {
        "detect" => {
            let type_ = params.enum_field("type", &["detect", "match"])?;
            let bg = params.require("bg")?.to_string();
            let input = DetectInput {
                kind: type_,
                bg,
                thumb: Some(params.get("thumb").unwrap_or("").to_string()),
            };
            let out = api::solve_detection(&input).map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())
        }
        "ocr" => {
            let type_ = params.enum_field("type", &["text", "math"])?;
            let action = params
                .get("action")
                .map(|s| s.to_string())
                .unwrap_or_else(|| "onnx".to_string());
            if action != "ai" && action != "onnx" {
                return Err("400:action: 需要 ai | onnx 之一".to_string());
            }
            let bg = params.require("bg")?.to_string();
            let input = OcrInput {
                kind: type_,
                action,
                bg,
                range: params.get("range").map(|s| s.to_string()),
            };
            let out = api::solve_ocr(&input).map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())
        }
        "rotate" => {
            let type_ = params.enum_field("type", &["single", "nox", "tiktok"])?;
            let bg = params.require("bg")?.to_string();
            let input = RotateInput {
                kind: type_,
                bg,
                thumb: Some(params.get("thumb").unwrap_or("").to_string()),
            };
            let out = api::solve_rotate(&input).map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())
        }
        "slide" => {
            let type_ = params.enum_field("type", &["match", "compare"])?;
            let bg = params.require("bg")?.to_string();
            let thumb = params.require("thumb")?.to_string();
            let input = SlideInput {
                kind: type_,
                bg,
                thumb,
            };
            let out = api::solve_slide(&input).map_err(|e| e.to_string())?;
            serde_json::to_value(out).map_err(|e| e.to_string())
        }
        _ => Err("400:路由不存在".to_string()),
    }
}

async fn docs_handler(State(state): State<Arc<AppState>>) -> Response {
    if !state.openapi_enable {
        return error_response(StatusCode::NOT_FOUND, "路由不存在");
    }
    json_response(StatusCode::OK, openapi_document())
}

fn openapi_document() -> Value {
    json!({
        "openapi": "3.1.0",
        "info": {
            "title": format!("{APP_NAME} API"),
            "version": APP_VERSION,
            "description": APP_DESC
        },
        "tags": [{"name": "captcha"}, {"name": "health"}],
        "paths": {
            "/captcha/detect": {"post": {"tags": ["captcha"], "summary": "目标检测 / 双图匹配"}},
            "/captcha/ocr": {"post": {"tags": ["captcha"], "summary": "文字 / 算术识别"}},
            "/captcha/rotate": {"post": {"tags": ["captcha"], "summary": "旋转角度识别"}},
            "/captcha/slide": {"post": {"tags": ["captcha"], "summary": "滑块位置识别"}},
            "/health": {"get": {"tags": ["health"], "summary": "健康检查"}}
        }
    })
}

async fn static_handler(Path(name): Path<String>) -> Response {
    if name != "favicon.ico" && name != "robots.txt" {
        return error_response(StatusCode::NOT_FOUND, "路由不存在");
    }
    let path = resolve_path(&format!("public/{name}"));
    match std::fs::read(&path) {
        Ok(bytes) => {
            let mime = if name.ends_with(".ico") {
                "image/x-icon"
            } else {
                "text/plain"
            };
            (
                StatusCode::OK,
                [
                    (header::CONTENT_TYPE, mime),
                    (header::CACHE_CONTROL, "max-age=604800"),
                ],
                bytes,
            )
                .into_response()
        }
        Err(_) => error_response(StatusCode::NOT_FOUND, format!("{name} not found")),
    }
}

async fn not_found() -> Response {
    error_response(StatusCode::NOT_FOUND, "路由不存在")
}

async fn cors_middleware(
    method: Method,
    headers: HeaderMap,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let request_id = headers
        .get("X-Request-ID")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
        .unwrap_or_else(generate_request_id);

    let mut response = if method == Method::OPTIONS {
        StatusCode::NO_CONTENT.into_response()
    } else {
        next.run(request).await
    };

    let origin = headers
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string());

    let h = response.headers_mut();
    h.insert(
        "Access-Control-Allow-Origin",
        HeaderValue::from_str(origin.as_deref().unwrap_or("*"))
            .unwrap_or_else(|_| HeaderValue::from_static("*")),
    );
    h.insert(
        "Access-Control-Allow-Headers",
        HeaderValue::from_static("undefined"),
    );
    h.insert(
        "Access-Control-Allow-Methods",
        HeaderValue::from_static("GET, POST, PUT, DELETE, OPTIONS"),
    );
    h.insert("Access-Control-Max-Age", HeaderValue::from_static("5"));
    h.insert("Vary", HeaderValue::from_static("*"));
    h.insert(
        "Access-Control-Expose-Headers",
        HeaderValue::from_static("X-Request-ID"),
    );
    if let Ok(v) = HeaderValue::from_str(&request_id) {
        h.insert("X-Request-ID", v);
    }
    response
}

fn generate_request_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id() as u64;

    let a = (nanos ^ (pid << 32)) as u32;
    let b = (nanos >> 32) as u16;
    let c = 0x4000u16 | ((n as u16) & 0x0fff);
    let d = 0x8000u16 | (((nanos >> 16) as u16) & 0x3fff);
    let e = ((nanos as u64) << 20) ^ pid ^ n;
    format!(
        "{a:08x}-{b:04x}-{c:04x}-{d:04x}-{:012x}",
        e & 0xffffffffffff
    )
}

/// 启动 HTTP 服务（阻塞）。
pub async fn start() -> Result<()> {
    let conf = config();

    let init = tokio::task::spawn_blocking(|| -> Result<()> {
        let mut last_err = None;
        for (name, f) in [
            ("detect", api::init_detect as fn() -> Result<()>),
            ("ocr", api::init_ocr as fn() -> Result<()>),
            ("rotate", api::init_rotate as fn() -> Result<()>),
            ("slide", api::init_slide as fn() -> Result<()>),
        ] {
            if let Err(err) = f() {
                eprintln!("[WARN] 初始化 {name} 失败: {err}");
                last_err = Some(err);
            }
        }
        match last_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    })
    .await?;

    if let Err(err) = init {
        print_start_fail(&err.to_string());
        std::process::exit(1);
    }

    let state = Arc::new(AppState {
        auth_keys: conf.auth.keys.clone(),
        openapi_enable: conf.server.openapi_enable,
    });

    let app = Router::new()
        .route("/health", get(health_handler).fallback(not_found))
        .route("/captcha/{kind}", post(captcha_handler).fallback(not_found))
        .route("/docs", get(docs_handler).fallback(not_found))
        .route("/{name}", get(static_handler).fallback(not_found))
        .fallback(not_found)
        .layer(axum::middleware::from_fn(cors_middleware))
        .with_state(state);

    let addr = format!("0.0.0.0:{}", conf.server.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;

    print_start_success();
    print_info(conf.server.port, conf.server.openapi_enable);

    axum::serve(listener, app).await?;
    Ok(())
}

fn print_start_success() {
    println!("{} 服务启动成功 {}", "=".repeat(23), "=".repeat(23));
}

fn print_start_fail(msg: &str) {
    println!("{} 服务启动失败 {}", "=".repeat(23), "=".repeat(23));
    println!("{msg}");
    println!("{}", "=".repeat(60));
}

fn print_info(port: u16, openapi: bool) {
    println!("{} 信息 {}", "=".repeat(27), "=".repeat(27));
    println!("地址: http://127.0.0.1:{port}");
    if openapi {
        println!("文档: http://127.0.0.1:{port}/docs");
    }
    println!("项目: https://github.com/Hiram-Wong/captcha-bypass");
    println!(
        "版本: {} | 系统: {} | 架构: {}",
        APP_VERSION,
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    println!("{}", "=".repeat(60));
}
