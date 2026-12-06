//! 文字 / 算术验证码识别（ONNX + AI 兜底）。

use anyhow::{anyhow, Result};
use serde::Serialize;

use crate::ai::AiService;
use crate::config::{config, resolve_path};
use crate::image::{decode_base64_image, jimp_resize};
use crate::logger::Log;
use crate::ort::{ctc_greedy_decode, CtcOptions};

use super::ModelSlot;

static OCR: ModelSlot = ModelSlot::new("ocr");
static LOG: Log = Log::new("MODULE<ocr>");

#[derive(Debug, Clone, Serialize)]
pub struct TextResult {
    pub code: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct MathResult {
    pub formula: String,
    #[serde(serialize_with = "ser_json_number")]
    pub result: f64,
}

/// 与 `JSON.stringify` 对齐：整数不带小数点，非有限值输出 null。
fn ser_json_number<S: serde::Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
    if !value.is_finite() {
        return serializer.serialize_none();
    }
    if value.fract() == 0.0 && value.abs() < 9e15 {
        serializer.serialize_i64(*value as i64)
    } else {
        serializer.serialize_f64(*value)
    }
}

/// OCR 结果（`text` 或 `math` 两种形态）。
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum OcrResult {
    Math(MathResult),
    Text(TextResult),
}

fn charset() -> Result<&'static Vec<String>> {
    use once_cell::sync::OnceCell;
    static CHARSET: OnceCell<Vec<String>> = OnceCell::new();

    CHARSET.get_or_try_init(|| {
        let conf = config();
        let path = resolve_path(&conf.ocr.charset_path);
        let raw = std::fs::read_to_string(&path)
            .map_err(|_| anyhow!("OCR charset file not found"))?;
        load_charset(&raw)
    })
}

fn load_charset(input: &str) -> Result<Vec<String>> {
    if input.trim().is_empty() {
        return Err(anyhow!("Charset is empty"));
    }

    let mut charset: Vec<String> = if input.trim_start().starts_with('[') {
        serde_json::from_str::<Vec<String>>(input).map_err(|_| anyhow!("Invalid charset format"))?
    } else if input.contains('\n') {
        input.split('\n').map(|s| s.to_string()).collect()
    } else {
        input.chars().map(|c| c.to_string()).collect()
    };

    if charset.is_empty() {
        return Err(anyhow!("Charset is empty"));
    }

    if charset.first().map(|s| !s.is_empty()).unwrap_or(true) {
        charset.insert(0, String::new());
    }

    Ok(charset)
}

pub fn init() -> Result<()> {
    OCR.get()?;
    charset()?;
    Ok(())
}

fn preprocess(base64: &str) -> Result<(Vec<f32>, (usize, usize))> {
    let conf = config();
    let [img_c, img_h, img_w] = conf.ocr.shape;
    let (mean, std) = (conf.ocr.mean, conf.ocr.std);

    let img = decode_base64_image(base64)?;
    if img.h == 0 || img.w == 0 {
        return Err(anyhow!("invalid image"));
    }

    let ratio = img.w as f64 / img.h as f64;
    let max_width = if img_w > 0 {
        img_w
    } else {
        (img_h as f64 * ratio).ceil() as usize
    };

    let resized_w = if img_w > 0 && (img_h as f64 * ratio).ceil() as usize > img_w {
        img_w
    } else {
        ((img_h as f64 * ratio).ceil() as usize).max(1)
    };

    let resized = jimp_resize(&img, resized_w, img_h);

    let channel_size = max_width * img_h;
    let mut float_data = vec![0f32; img_c * channel_size];

    for c in 0..img_c {
        let channel_offset = c * channel_size;
        for y in 0..resized.h {
            for x in 0..resized.w {
                let src_idx = (y * resized.w + x) * 4;
                let v: u8 = if img_c == 1 {
                    // 单通道（如 dddd 模型）：ITU-R 601-2 亮度（对齐 PIL convert('L')）
                    let [r, g, b, _] = [resized.data[src_idx],
                                        resized.data[src_idx + 1],
                                        resized.data[src_idx + 2],
                                        resized.data[src_idx + 3]];
                    (((r as u32 * 299 + g as u32 * 587 + b as u32 * 114) / 1000) as u16) as u8
                } else {
                    resized.data[src_idx + c]
                };
                let dst_idx = channel_offset + y * max_width + x;
                float_data[dst_idx] = (v as f32 / 255.0 - mean) / std;
            }
        }
    }

    Ok((float_data, (img_h, max_width)))
}

fn allowed_indices(vocab: &[String], ranges: Option<&std::collections::HashSet<char>>) -> Option<Vec<usize>> {
    ranges.map(|set| {
        vocab
            .iter()
            .enumerate()
            .filter(|(_, ch)| {
                let mut it = ch.chars();
                match (it.next(), it.next()) {
                    (Some(c), None) => set.contains(&c),
                    _ => false,
                }
            })
            .map(|(i, _)| i)
            .collect()
    })
}

pub fn text_onxx(bg_base64: &str, ranges: Option<&std::collections::HashSet<char>>) -> Result<TextResult> {
    let pool = OCR.get()?;
    let (float_data, size) = preprocess(bg_base64)?;
    let conf = config();
    let [c, _, _] = conf.ocr.shape;

    let out = pool.run_nchw(float_data, c, size.0, size.1)?;

    let vocab = charset()?;
    let conf_ranges: Option<std::collections::HashSet<char>> = if !conf.ocr.charset_ranges.is_empty() {
        Some(conf.ocr.charset_ranges.chars().collect())
    } else {
        None
    };
    let effective = ranges.or(conf_ranges.as_ref());
    let allowed = allowed_indices(vocab, effective);

    let decoded = ctc_greedy_decode(
        &out,
        vocab,
        &CtcOptions {
            blank_index: 0,
            merge_repeated: true,
            allowed_indices: allowed.as_deref(),
            layout_tnc: conf.ocr.layout_tnc,
        },
    );

    LOG.debug(format!("raw ctc decode: {decoded}"));
    let result: String = decoded.chars().filter(|c| !c.is_whitespace()).collect();
    LOG.debug(format!("trim ctc decode: {result}"));

    Ok(TextResult { code: result })
}

pub fn math_onnx(bg_base64: &str, ranges: Option<&std::collections::HashSet<char>>) -> Result<MathResult> {
    let limit = ranges
        .cloned()
        .unwrap_or_else(default_math_ranges);
    let text = text_onxx(bg_base64, Some(&limit))?;

    let code = normalize_nfkc(&text.code);
    let code = strip_suffix_char(&code, "27");
    let code = strip_suffix_char(&code, "7");

    let formula = crate::format::to_math(&code);
    if formula.is_empty() {
        return Err(anyhow!("Formula expression error"));
    }

    let result = crate::format::eval_expression(&formula)
        .map_err(|_| anyhow!("Invalid formula expression"))?;
    if result.is_nan() {
        return Err(anyhow!("Invalid formula expression"));
    }

    Ok(MathResult { formula, result })
}

pub fn text_ai(bg_base64: &str, ranges: Option<&std::collections::HashSet<char>>) -> Result<TextResult> {
    let svc = AiService::new();
    let text = svc.ocr_text(bg_base64, ranges)?;
    LOG.debug(format!("raw ai completion: {text}"));
    let result: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    LOG.debug(format!("trim ai completion: {result}"));
    Ok(TextResult { code: result })
}

pub fn math_ai(bg_base64: &str, ranges: Option<&std::collections::HashSet<char>>) -> Result<MathResult> {
    let limit = ranges.cloned().unwrap_or_else(default_math_ranges);
    let text = text_ai(bg_base64, Some(&limit))?;

    let code = normalize_nfkc(&text.code);
    // LaTeX 包裹与运算符规整
    let code = strip_latex(&code);

    let formula = crate::format::to_math(&code);
    if formula.is_empty() {
        return Err(anyhow!("Formula expression error"));
    }
    let result = crate::format::eval_expression(&formula)
        .map_err(|_| anyhow!("Invalid formula expression"))?;
    if result.is_nan() {
        return Err(anyhow!("Invalid formula expression"));
    }
    Ok(MathResult { formula, result })
}

fn strip_suffix_char(s: &str, suffix: &str) -> String {
    if let Some(stripped) = s.strip_suffix(suffix) {
        stripped.to_string()
    } else {
        s.to_string()
    }
}

fn strip_latex(input: &str) -> String {
    let mut s = input.to_string();
    for (open, close) in [("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)")] {
        while let Some(start) = s.find(open) {
            if let Some(rel_end) = s[start + open.len()..].find(close) {
                let end = start + open.len() + rel_end;
                let inner = s[start + open.len()..end].to_string();
                s = format!("{}{}{}", &s[..start], inner, &s[end + close.len()..]);
            } else {
                break;
            }
        }
    }
    // \boxed{...}
    while let Some(start) = s.find("\\boxed{") {
        if let Some(rel_end) = s[start + 7..].find('}') {
            let end = start + 7 + rel_end;
            let inner = s[start + 7..end].to_string();
            s = format!("{}{}{}", &s[..start], inner, &s[end + 1..]);
        } else {
            s = s.replace("\\boxed", "");
            break;
        }
    }
    s = s.replace("\\times", "*").replace("\\cdot", "*").replace("\\div", "/");
    // 轻量解包 {..}
    loop {
        let mut changed = false;
        let chars: Vec<char> = s.chars().collect();
        let mut out = String::new();
        let mut i = 0;
        while i < chars.len() {
            if chars[i] == '{' {
                if let Some(rel) = chars[i + 1..].iter().position(|c| *c == '}') {
                    let end = i + 1 + rel;
                    let inner: String = chars[i + 1..end].iter().collect();
                    if !inner.contains('{') && !inner.contains('}') {
                        out.push_str(&inner);
                        i = end + 1;
                        changed = true;
                        continue;
                    }
                }
            }
            out.push(chars[i]);
            i += 1;
        }
        s = out;
        if !changed {
            break;
        }
    }
    s
}

fn default_math_ranges() -> std::collections::HashSet<char> {
    let mut set = std::collections::HashSet::new();
    for c in "0123456789①②③④⑤⑥⑦⑧⑨零一二三四五六七八九〇壹贰叁肆伍陆柒捌玖加减乘除等+-*x÷/=?".chars() {
        set.insert(c);
    }
    set
}

pub fn normalize_nfkc(input: &str) -> String {
    use unicode_normalization::UnicodeNormalization;
    input.nfkc().collect()
}

/// 统一入口（对齐 `OcrCaptchaService`）。
pub fn solve(
    kind: &str,
    action: &str,
    bg_base64: &str,
    range: Option<&str>,
) -> Result<OcrResult> {
    init()?;
    let limit: Option<std::collections::HashSet<char>> =
        range.map(|r| r.chars().collect());

    match kind {
        "math" => {
            let r = match action {
                "ai" => math_ai(bg_base64, limit.as_ref())?,
                _ => math_onnx(bg_base64, limit.as_ref())?,
            };
            LOG.debug(format!("math ocr 识别结果: {} = {}", r.formula, r.result));
            Ok(OcrResult::Math(r))
        }
        "text" => {
            let r = match action {
                "ai" => text_ai(bg_base64, limit.as_ref())?,
                _ => text_onxx(bg_base64, limit.as_ref())?,
            };
            LOG.debug(format!("text ocr 识别结果: {}", r.code));
            Ok(OcrResult::Text(r))
        }
        _ => Err(anyhow!("不支持的识别类型")),
    }
}
