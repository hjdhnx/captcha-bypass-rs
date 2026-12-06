//! 图像读写与 Jimp 兼容的双线性缩放实现。

use anyhow::{anyhow, Result};
use base64::Engine;

/// RGBA8 位图。
#[derive(Clone)]
pub struct Rgba {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

impl Rgba {
    pub fn new(w: usize, h: usize, data: Vec<u8>) -> Self {
        Self { w, h, data }
    }

    pub fn pixel(&self, x: usize, y: usize) -> [u8; 4] {
        let i = (y * self.w + x) * 4;
        [
            self.data[i],
            self.data[i + 1],
            self.data[i + 2],
            self.data[i + 3],
        ]
    }

    /// 裁剪，越界部分使用透明像素填充（对齐 Jimp crop 行为）。
    pub fn crop(&self, x: i64, y: i64, w: usize, h: usize) -> Rgba {
        let mut out = vec![0u8; w * h * 4];
        for dy in 0..h {
            let sy = y + dy as i64;
            if sy < 0 || sy >= self.h as i64 {
                continue;
            }
            for dx in 0..w {
                let sx = x + dx as i64;
                if sx < 0 || sx >= self.w as i64 {
                    continue;
                }
                let src = ((sy as usize) * self.w + sx as usize) * 4;
                let dst = (dy * w + dx) * 4;
                out[dst..dst + 4].copy_from_slice(&self.data[src..src + 4]);
            }
        }
        Rgba::new(w, h, out)
    }
}

/// 解码 PNG/JPEG/WebP/GIF/BMP/TIFF 为 RGBA。
pub fn decode_bytes(bytes: &[u8]) -> Result<Rgba> {
    let img = image::load_from_memory(bytes).map_err(|err| anyhow!("invalid image: {err}"))?;
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    Ok(Rgba::new(w as usize, h as usize, rgba.into_raw()))
}

/// 去掉 `data:image/xxx;base64,` 前缀。
pub fn strip_data_uri(input: &str) -> &str {
    if let Some(pos) = input.find(";base64,") {
        if input.starts_with("data:") {
            return &input[pos + 8..];
        }
    }
    input
}

/// 解码 base64 图片（可带 data URI 前缀）。
pub fn decode_base64_image(input: &str) -> Result<Rgba> {
    let raw = strip_data_uri(input.trim());
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(raw.as_bytes())
        .map_err(|err| anyhow!("invalid base64 image: {err}"))?;
    decode_bytes(&bytes)
}

/// 将 RGBA 编码为 PNG data URI（对齐 Jimp `getBase64('image/png')`）。
pub fn encode_png_data_uri(img: &Rgba) -> Result<String> {
    let buf: image::RgbaImage =
        image::ImageBuffer::from_raw(img.w as u32, img.h as u32, img.data.clone())
            .ok_or_else(|| anyhow!("invalid image buffer"))?;
    let mut out = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba8(buf)
        .write_to(&mut out, image::ImageFormat::Png)
        .map_err(|err| anyhow!("failed to encode png: {err}"))?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(out.get_ref());
    Ok(format!("data:image/png;base64,{b64}"))
}

/// 图片字节嗅探出的 MIME。
pub fn sniff_mime(bytes: &[u8]) -> Option<&'static str> {
    match image::guess_format(bytes).ok()? {
        image::ImageFormat::Png => Some("image/png"),
        image::ImageFormat::Jpeg => Some("image/jpeg"),
        image::ImageFormat::WebP => Some("image/webp"),
        image::ImageFormat::Gif => Some("image/gif"),
        image::ImageFormat::Bmp => Some("image/bmp"),
        image::ImageFormat::Tiff => Some("image/tiff"),
        _ => None,
    }
}

pub fn is_image_mime(mime: &str) -> bool {
    mime.to_lowercase().starts_with("image/")
}

fn b64_encode(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn is_http(value: &str) -> bool {
    let lower = value.to_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://")
}

/// 对齐 `toImageBase64`：支持 data URI / URL / 本地路径 / 裸 base64。
pub fn to_image_base64(input: &str) -> Result<String> {
    let trimmed = input.trim();

    if trimmed.starts_with("data:") && trimmed.contains(";base64,") {
        return Ok(trimmed.to_string());
    }

    if is_http(trimmed) {
        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .map_err(|err| anyhow!("HTTP 客户端初始化失败: {err}"))?;
        let resp = client
            .get(trimmed)
            .send()
            .map_err(|_| anyhow!("无法访问图片链接"))?;
        if !resp.status().is_success() {
            return Err(anyhow!("无法访问图片链接"));
        }
        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        if !is_image_mime(&content_type) {
            return Err(anyhow!("链接资源不是图片"));
        }
        let bytes = resp.bytes().map_err(|_| anyhow!("无法访问图片链接"))?;
        return Ok(format!("data:{content_type};base64,{}", b64_encode(&bytes)));
    }

    let path = std::path::Path::new(trimmed);
    if path.exists() && path.is_file() {
        if let Ok(bytes) = std::fs::read(path) {
            if let Some(mime) = sniff_mime(&bytes) {
                return Ok(format!("data:{mime};base64,{}", b64_encode(&bytes)));
            }
        }
    }

    if let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(trimmed.as_bytes()) {
        if let Some(mime) = sniff_mime(&bytes) {
            return Ok(format!("data:{mime};base64,{trimmed}"));
        }
    }

    Err(anyhow!("不支持的图片数据类型"))
}

/// 对齐 `base64ToMediaType`。
pub fn base64_to_media_type(input: &str) -> Result<String> {
    let trimmed = input.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        if let Some(pos) = rest.find(";base64,") {
            return Ok(rest[..pos].to_string());
        }
    }
    Err(anyhow!("无效的 base64 数据"))
}

fn js_round(v: f64) -> f64 {
    (v + 0.5).floor()
}

fn clamp_u8(v: f64) -> u8 {
    if v.is_nan() || v <= 0.0 {
        0
    } else if v >= 255.0 {
        255
    } else {
        v as u8
    }
}

/// Jimp `resize` 的精确移植（2-pass：宽度 pass → 高度 pass）。
///
/// 缩小时使用 alpha 加权的面积平均，放大时使用带端点复制的线性插值；
/// 中间缓冲为 f32，最终写入时取整（对齐 JS Math.round）。
pub fn jimp_resize(src: &Rgba, target_w: usize, target_h: usize) -> Rgba {
    let target_w = target_w.max(1);
    let target_h = target_h.max(1);
    if src.w == 0 || src.h == 0 {
        return Rgba::new(target_w, target_h, vec![0; target_w * target_h * 4]);
    }
    if src.w == target_w && src.h == target_h {
        return src.clone();
    }

    let width_pass = resize_width(src, target_w);
    resize_height(&width_pass, src.w, target_w, target_h)
}

fn resize_width(src: &Rgba, target_w: usize) -> Vec<f32> {
    let src_w = src.w;
    let src_h = src.h;
    let mut out = vec![0f32; target_w * src_h * 4];

    if src_w == target_w {
        for i in 0..(src_w * src_h * 4) {
            out[i] = src.data[i] as f32;
        }
        return out;
    }

    let ratio = src_w as f64 / target_w as f64;

    if ratio < 1.0 {
        // 放大：线性插值（端点复制）
        let mut tx = 0usize;
        let mut weight = 0f64;
        while weight < 1.0 / 3.0 && tx < target_w {
            for y in 0..src_h {
                let s = (y * src_w) * 4;
                let d = (y * target_w + tx) * 4;
                out[d..d + 4].copy_from_slice(&[
                    src.data[s] as f32,
                    src.data[s + 1] as f32,
                    src.data[s + 2] as f32,
                    src.data[s + 3] as f32,
                ]);
            }
            tx += 1;
            weight += ratio;
        }
        weight -= 1.0 / 3.0;

        let stop = (src_w - 1) as f64;
        while weight < stop && tx < target_w {
            let second = weight % 1.0;
            let first = 1.0 - second;
            let base = weight.floor() as usize;
            for y in 0..src_h {
                let p0 = (y * src_w + base) * 4;
                let p1 = p0 + 4;
                let d = (y * target_w + tx) * 4;
                for c in 0..4 {
                    out[d + c] =
                        (src.data[p0 + c] as f64 * first + src.data[p1 + c] as f64 * second) as f32;
                }
            }
            tx += 1;
            weight += ratio;
        }

        while tx < target_w {
            for y in 0..src_h {
                let s = (y * src_w + src_w - 1) * 4;
                let d = (y * target_w + tx) * 4;
                out[d..d + 4].copy_from_slice(&[
                    src.data[s] as f32,
                    src.data[s + 1] as f32,
                    src.data[s + 2] as f32,
                    src.data[s + 3] as f32,
                ]);
            }
            tx += 1;
        }
        return out;
    }

    // 缩小：面积加权（alpha 感知，透明像素不计入颜色）
    for tx in 0..target_w {
        let start = tx as f64 * ratio;
        let end = start + ratio;
        let first = start.floor() as usize;
        let last = (end.ceil() as usize).min(src_w);

        for y in 0..src_h {
            let mut acc = [0f64; 3];
            let mut alpha_acc = 0f64;
            let mut weight_sum = 0f64;

            for sx in first..last {
                let w = (end.min(sx as f64 + 1.0) - start.max(sx as f64)).max(0.0);
                if w <= 0.0 {
                    continue;
                }
                let p = (y * src_w + sx) * 4;
                let a = src.data[p + 3];
                if a != 0 {
                    acc[0] += src.data[p] as f64 * w;
                    acc[1] += src.data[p + 1] as f64 * w;
                    acc[2] += src.data[p + 2] as f64 * w;
                    weight_sum += w;
                }
                alpha_acc += a as f64 * w;
            }

            let d = (y * target_w + tx) * 4;
            let inv = if weight_sum > 0.0 { 1.0 / weight_sum } else { 0.0 };
            out[d] = (acc[0] * inv) as f32;
            out[d + 1] = (acc[1] * inv) as f32;
            out[d + 2] = (acc[2] * inv) as f32;
            out[d + 3] = (alpha_acc / ratio) as f32;
        }
    }

    out
}

fn resize_height(src: &[f32], _src_w: usize, target_w: usize, target_h: usize) -> Rgba {
    let src_h = src.len() / (target_w * 4).max(1);
    let mut out = vec![0u8; target_w * target_h * 4];

    if src_h == target_h {
        for i in 0..(target_w * target_h * 4) {
            out[i] = clamp_u8(src[i] as f64);
        }
        return Rgba::new(target_w, target_h, out);
    }

    let ratio = src_h as f64 / target_h as f64;
    let stride = target_w * 4;

    if ratio < 1.0 {
        let mut ty = 0usize;
        let mut weight = 0f64;
        while weight < 1.0 / 3.0 && ty < target_h {
            for i in 0..stride {
                out[ty * stride + i] = clamp_u8(js_round(src[i] as f64));
            }
            ty += 1;
            weight += ratio;
        }
        weight -= 1.0 / 3.0;

        let stop = (src_h - 1) as f64;
        while weight < stop && ty < target_h {
            let second = weight % 1.0;
            let first = 1.0 - second;
            let row0 = weight.floor() as usize * stride;
            let row1 = row0 + stride;
            for i in 0..stride {
                let v = src[row0 + i] as f64 * first + src[row1 + i] as f64 * second;
                out[ty * stride + i] = clamp_u8(js_round(v));
            }
            ty += 1;
            weight += ratio;
        }
        while ty < target_h {
            let row = (src_h - 1) * stride;
            for i in 0..stride {
                out[ty * stride + i] = clamp_u8(js_round(src[row + i] as f64));
            }
            ty += 1;
        }
        return Rgba::new(target_w, target_h, out);
    }

    for ty in 0..target_h {
        let start = ty as f64 * ratio;
        let end = start + ratio;
        let first = start.floor() as usize;
        let last = (end.ceil() as usize).min(src_h);

        for x in 0..target_w {
            let mut acc = [0f64; 3];
            let mut alpha_acc = 0f64;
            let mut weight_sum = 0f64;

            for sy in first..last {
                let w = (end.min(sy as f64 + 1.0) - start.max(sy as f64)).max(0.0);
                if w <= 0.0 {
                    continue;
                }
                let p = sy * stride + x * 4;
                let a = src[p + 3] as f64;
                if a > 0.0 {
                    acc[0] += src[p] as f64 * w;
                    acc[1] += src[p + 1] as f64 * w;
                    acc[2] += src[p + 2] as f64 * w;
                    weight_sum += w;
                }
                alpha_acc += a as f64 * w;
            }

            let d = ty * stride + x * 4;
            let inv = if weight_sum > 0.0 { 1.0 / weight_sum } else { 0.0 };
            out[d] = clamp_u8(js_round(acc[0] * inv));
            out[d + 1] = clamp_u8(js_round(acc[1] * inv));
            out[d + 2] = clamp_u8(js_round(acc[2] * inv));
            out[d + 3] = clamp_u8(js_round(alpha_acc / ratio));
        }
    }

    Rgba::new(target_w, target_h, out)
}

/// 字节转 base64（标准字母表）。
pub fn b64_from_bytes(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}
