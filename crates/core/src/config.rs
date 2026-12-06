//! 配置：与 TS 版 `config.ts` 保持一致的环境变量语义与默认值。

use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct Conf {
    pub node_env: String,
    pub log_level: String,
    pub server: ServerConf,
    pub auth: AuthConf,
    pub detect: DetectConf,
    pub ocr: OcrConf,
    pub rotate: RotateConf,
    pub ai: AiConf,
}

#[derive(Debug, Clone)]
pub struct ServerConf {
    pub port: u16,
    pub openapi_enable: bool,
}

#[derive(Debug, Clone)]
pub struct AuthConf {
    pub keys: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct DetectConf {
    pub model_path: String,
    pub shape: [usize; 3],
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

#[derive(Debug, Clone)]
pub struct OcrConf {
    pub model_path: String,
    pub charset_path: String,
    pub charset_ranges: String,
    pub shape: [usize; 3],
    pub mean: f32,
    pub std: f32,
    pub layout_tnc: bool,
}

#[derive(Debug, Clone)]
pub struct RotateConf {
    pub model_path: String,
    pub shape: [usize; 3],
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

#[derive(Debug, Clone)]
pub struct AiConf {
    pub ai_type: String,
    pub base_url: String,
    pub api_key: String,
    pub ocr_model: String,
    pub model: String,
}

static CONFIG: OnceLock<Conf> = OnceLock::new();

/// 全局配置（首次访问时加载 `.env` 与进程环境变量）。
pub fn config() -> &'static Conf {
    CONFIG.get_or_init(|| match try_config() {
        Ok(c) => c,
        Err(err) => panic!("Config validation failed:\n{err}"),
    })
}

fn env_raw(key: &str) -> Option<String> {
    std::env::var(key).ok()
}

fn parse_bool(key: &str, default: bool) -> Result<bool, String> {
    match env_raw(key) {
        None => Ok(default),
        Some(v) => {
            let v = v.trim().to_lowercase();
            match v.as_str() {
                "1" | "true" | "yes" | "on" => Ok(true),
                "0" | "false" | "no" | "off" | "" => Ok(false),
                _ => Err(format!("{key}: 需要布尔值，实际为 {v}")),
            }
        }
    }
}

/// 解析 `[1,2,3]` 形式的数组，允许 JSON5 里的空格、尾逗号与单引号。
pub fn parse_number_array(input: &str) -> Option<Vec<f64>> {
    let trimmed = input.trim();
    if !trimmed.starts_with('[') || !trimmed.ends_with(']') {
        return None;
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let mut out = Vec::new();
    for part in inner.split(',') {
        let p = part.trim().trim_matches('\'').trim_matches('"');
        if p.is_empty() {
            continue;
        }
        out.push(p.parse::<f64>().ok()?);
    }
    Some(out)
}

/// 解析 `["a","b"]` 形式的字符串数组。
pub fn parse_string_array(input: &str) -> Option<Vec<String>> {
    if let Ok(v) = serde_json::from_str::<Vec<String>>(input) {
        return Some(v);
    }
    let trimmed = input.trim();
    if !trimmed.starts_with('[') || !trimmed.ends_with(']') {
        return None;
    }
    let inner = &trimmed[1..trimmed.len() - 1];
    let mut out = Vec::new();
    for part in inner.split(',') {
        let p = part.trim().trim_matches('\'').trim_matches('"').trim();
        if p.is_empty() {
            continue;
        }
        out.push(p.to_string());
    }
    Some(out)
}

fn num_array<const N: usize>(key: &str, default: [f64; N]) -> Result<[f64; N], String> {
    match env_raw(key) {
        None => Ok(default),
        Some(v) => {
            let parsed = parse_number_array(&v).ok_or_else(|| format!("{key}: 需要数字数组"))?;
            if parsed.len() != N {
                return Err(format!("{key}: 需要 {N} 个数字"));
            }
            let mut out = [0f64; N];
            out.copy_from_slice(&parsed);
            Ok(out)
        }
    }
}

fn try_config() -> Result<Conf, String> {
    let _ = dotenvy::dotenv();

    let node_env = env_raw("NODE_ENV").unwrap_or_else(|| "production".to_string());
    if node_env != "development" && node_env != "production" {
        return Err(format!("NODE_ENV: 非法取值 {node_env}"));
    }

    let log_level = env_raw("LOG_LEVEL").unwrap_or_else(|| "none".to_string());
    if !["silly", "debug", "info", "warn", "error", "none"].contains(&log_level.as_str()) {
        return Err(format!("LOG_LEVEL: 非法取值 {log_level}"));
    }

    let port = match env_raw("PORT") {
        None => 7788u16,
        Some(v) => v
            .trim()
            .parse::<u16>()
            .map_err(|_| format!("PORT: 非法端口 {v}"))?,
    };
    if port == 0 {
        return Err("PORT: 端口需在 1-65535 之间".to_string());
    }

    let openapi_enable = parse_bool("OPENAPI_ENABLE", false)?;
    let auth_keys = match env_raw("AUTH_KEYS") {
        None => Vec::new(),
        Some(v) => {
            if v.trim().is_empty() {
                Vec::new()
            } else {
                parse_string_array(&v).ok_or_else(|| "AUTH_KEYS: 需要字符串数组".to_string())?
            }
        }
    };

    let detect_shape = num_array::<3>("DETECT_SHAPE", [3.0, 416.0, 416.0])?;
    let detect_mean = num_array::<3>("DETECT_MEAN", [0.0, 0.0, 0.0])?;
    let detect_std = num_array::<3>("DETECT_STD", [1.0, 1.0, 1.0])?;

    let ocr_shape = num_array::<3>("OCR_SHAPE", [3.0, 48.0, 320.0])?;
    let ocr_mean = env_raw("OCR_MEAN")
        .map(|v| v.trim().parse::<f32>())
        .transpose()
        .map_err(|_| "OCR_MEAN: 需要数字".to_string())?
        .unwrap_or(0.5f32);
    let ocr_std = env_raw("OCR_STD")
        .map(|v| v.trim().parse::<f32>())
        .transpose()
        .map_err(|_| "OCR_STD: 需要数字".to_string())?
        .unwrap_or(0.5f32);

    let layout = env_raw("OCR_CTC_LAYOUT").unwrap_or_else(|| "ntc".to_string());
    if layout != "ntc" && layout != "tnc" {
        return Err(format!("OCR_CTC_LAYOUT: 非法取值 {layout}"));
    }

    let rotate_shape = num_array::<3>("ROTATE_SHAPE", [3.0, 224.0, 224.0])?;
    let rotate_mean = num_array::<3>("ROTATE_MEAN", [0.485, 0.456, 0.406])?;
    let rotate_std = num_array::<3>("ROTATE_STD", [0.229, 0.224, 0.225])?;

    let ai_type = env_raw("AI_TYPE").unwrap_or_else(|| "openai".to_string());
    if !["anthropic", "google", "ollama", "openai", "openai-response"].contains(&ai_type.as_str()) {
        return Err(format!("AI_TYPE: 非法取值 {ai_type}"));
    }

    Ok(Conf {
        node_env,
        log_level,
        server: ServerConf {
            port,
            openapi_enable,
        },
        auth: AuthConf { keys: auth_keys },
        detect: DetectConf {
            model_path: env_raw("DETECT_MODEL_PATH").unwrap_or_else(|| "models/detect.onnx".into()),
            shape: [
                detect_shape[0] as usize,
                detect_shape[1] as usize,
                detect_shape[2] as usize,
            ],
            mean: [
                detect_mean[0] as f32,
                detect_mean[1] as f32,
                detect_mean[2] as f32,
            ],
            std: [detect_std[0] as f32, detect_std[1] as f32, detect_std[2] as f32],
        },
        ocr: OcrConf {
            model_path: env_raw("OCR_MODEL_PATH").unwrap_or_else(|| "models/ocr_pp.onnx".into()),
            charset_path: env_raw("OCR_CHARSET_PATH").unwrap_or_else(|| "models/ocr_pp.json".into()),
            charset_ranges: env_raw("OCR_CHARSET_RANGES").unwrap_or_default(),
            shape: [ocr_shape[0] as usize, ocr_shape[1] as usize, ocr_shape[2] as usize],
            mean: ocr_mean,
            std: ocr_std,
            layout_tnc: layout == "tnc",
        },
        rotate: RotateConf {
            model_path: env_raw("ROTATE_MODEL_PATH").unwrap_or_else(|| "models/rotate.onnx".into()),
            shape: [
                rotate_shape[0] as usize,
                rotate_shape[1] as usize,
                rotate_shape[2] as usize,
            ],
            mean: [
                rotate_mean[0] as f32,
                rotate_mean[1] as f32,
                rotate_mean[2] as f32,
            ],
            std: [rotate_std[0] as f32, rotate_std[1] as f32, rotate_std[2] as f32],
        },
        ai: AiConf {
            ai_type,
            base_url: env_raw("AI_BASE_URL").unwrap_or_default(),
            api_key: env_raw("AI_API_KEY").unwrap_or_default(),
            ocr_model: env_raw("AI_OCR_MODEL").unwrap_or_else(|| "PaddleOCR-VL-1.6".into()),
            model: env_raw("AI_MODEL").unwrap_or_else(|| "gpt-5.5".into()),
        },
    })
}

/// 模型池大小（每个会话独立，用于并发推理）。
pub fn pool_size() -> usize {
    env_raw("ORT_POOL_SIZE")
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(2)
}

/// ONNX 会话单次推理的 intra-op 线程数（0 = 交由 onnxruntime 决定，默认为物理核数）。
/// 实测 4 线程为延迟/稳定性最优点；>4 在多核机上易出现线程自旋导致的尾延迟抖动。
pub fn ort_intra_threads() -> usize {
    env_raw("ORT_INTRA_THREADS")
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(4)
}

/// 项目根目录：优先 `CAPTCHA_ROOT`，否则可执行文件所在目录。
pub fn root_path() -> std::path::PathBuf {
    if let Ok(root) = std::env::var("CAPTCHA_ROOT") {
        if !root.trim().is_empty() {
            return std::path::PathBuf::from(root);
        }
    }
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|p| p.to_path_buf()))
        .unwrap_or_else(|| std::path::PathBuf::from("."))
}

/// 相对路径解析：优先根目录，其次当前工作目录（便于开发期直接运行）。
pub fn resolve_path(path: &str) -> std::path::PathBuf {
    let p = std::path::Path::new(path);
    if p.is_absolute() {
        return p.to_path_buf();
    }
    let rooted = root_path().join(p);
    if rooted.exists() {
        return rooted;
    }
    let cwd = std::path::PathBuf::from(path);
    if cwd.exists() {
        return cwd;
    }
    rooted
}
