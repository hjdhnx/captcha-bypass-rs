//! 对外服务入口（对齐 `packages/core/src/index.ts`）。

use anyhow::{anyhow, Result};

use crate::captcha::{detect, ocr, rotate, slide};
use crate::image::to_image_base64;
use crate::logger::Log;

static LOG: Log = Log::new("SERVICE<captcha>");

pub struct DetectInput {
    pub kind: String,
    pub bg: String,
    pub thumb: Option<String>,
}

pub struct OcrInput {
    pub kind: String,
    pub action: String,
    pub bg: String,
    pub range: Option<String>,
}

pub struct RotateInput {
    pub kind: String,
    pub bg: String,
    pub thumb: Option<String>,
}

pub struct SlideInput {
    pub kind: String,
    pub bg: String,
    pub thumb: String,
}

pub fn init_detect() -> Result<()> {
    detect::init()
}

pub fn init_ocr() -> Result<()> {
    ocr::init()
}

pub fn init_rotate() -> Result<()> {
    rotate::init()
}

pub fn init_slide() -> Result<()> {
    slide::init()
}

pub fn solve_detection(input: &DetectInput) -> Result<Vec<detect::DetectItem>> {
    init_detect()?;

    let result = match input.kind.as_str() {
        "detect" => {
            let bg = to_image_base64(&input.bg)?;
            detect::detect(&bg)?
        }
        "match" => {
            let thumb = input
                .thumb
                .as_ref()
                .ok_or_else(|| anyhow!("缺少 thumb 参数"))?;
            let thumb_b64 = to_image_base64(thumb)?;
            let bg_b64 = to_image_base64(&input.bg)?;
            detect::match_thumb(&thumb_b64, &bg_b64)?
        }
        _ => return Err(anyhow!("不支持的识别类型")),
    };

    LOG.debug(format!("{} detect 检出 {} 个目标", input.kind, result.len()));
    Ok(result)
}

pub fn solve_ocr(input: &OcrInput) -> Result<ocr::OcrResult> {
    init_ocr()?;
    let bg = to_image_base64(&input.bg)?;
    let action = if input.action.is_empty() {
        "onnx"
    } else {
        input.action.as_str()
    };
    ocr::solve(&input.kind, action, &bg, input.range.as_deref())
}

pub fn solve_rotate(input: &RotateInput) -> Result<rotate::RotateResult> {
    init_rotate()?;

    let result = match input.kind.as_str() {
        "single" => {
            let bg = to_image_base64(&input.bg)?;
            rotate::single(&bg)?
        }
        "nox" | "tiktok" => {
            let thumb = input
                .thumb
                .as_ref()
                .ok_or_else(|| anyhow!("缺少 thumb 参数"))?;
            let thumb_b64 = to_image_base64(thumb)?;
            let bg_b64 = to_image_base64(&input.bg)?;
            if input.kind == "nox" {
                rotate::double_nox(&thumb_b64, &bg_b64)?
            } else {
                rotate::double_tiktok(&thumb_b64, &bg_b64)?
            }
        }
        _ => return Err(anyhow!("不支持的识别类型")),
    };

    LOG.debug(format!(
        "{} rotate 识别结果: 顺时针-{}, 逆时针-{}",
        input.kind, result.cw, result.ccw
    ));
    Ok(result)
}

pub fn solve_slide(input: &SlideInput) -> Result<slide::SlideResult> {
    init_slide()?;
    let bg = to_image_base64(&input.bg)?;
    let thumb = to_image_base64(&input.thumb)?;
    let result = slide::solve(&input.kind, &thumb, &bg)?;

    LOG.debug(format!(
        "{} slide 识别结果: x-{}, y-{}",
        input.kind, result.x, result.y
    ));
    Ok(result)
}
