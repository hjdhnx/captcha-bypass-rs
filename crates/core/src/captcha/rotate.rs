//! 旋转验证码：单图 ONNX 角度分类 + 双图 OpenCV 等价匹配（nox / tiktok）。

use anyhow::{anyhow, Result};
use rayon::prelude::*;
use serde::Serialize;

use crate::config::config;
use crate::cv::{self, Border, Gray};
use crate::image::{decode_base64_image, jimp_resize, Rgba};

use super::ModelSlot;

static ROTATE: ModelSlot = ModelSlot::new("rotate");

#[derive(Debug, Clone, Serialize)]
pub struct RotateResult {
    pub cw: i64,
    pub ccw: i64,
}

fn norm_deg(deg: f64) -> f64 {
    ((deg % 360.0) + 360.0) % 360.0
}

/// 对齐上游 1.1.3 `toRotateResult`：角度规范化到 [0,360)，ccw 取负角规范化。
fn to_rotate_result(cw: f64) -> RotateResult {
    let angle = norm_deg(cw.round());
    RotateResult {
        cw: angle as i64,
        ccw: norm_deg(-angle) as i64,
    }
}

pub fn init() -> Result<()> {
    ROTATE.get().map(|_| ())
}

fn preprocess(base64: &str) -> Result<(Vec<f32>, (usize, usize))> {
    let conf = config();
    let [img_c, img_h, img_w] = conf.rotate.shape;
    let (mean, std) = (conf.rotate.mean, conf.rotate.std);

    let img = decode_base64_image(base64)?;
    if img.w == 0 || img.h == 0 {
        return Err(anyhow!("invalid image"));
    }

    // 中心裁剪 size / sqrt(2)
    let output_size = (img.w as f64 / std::f64::consts::SQRT_2).floor() as usize;
    let crop_x = ((img.w as f64 - output_size as f64) / 2.0).floor() as i64;
    let crop_y = ((img.h as f64 - output_size as f64) / 2.0).floor() as i64;

    let cropped = img.crop(crop_x, crop_y, output_size.max(1), output_size.max(1));
    let resized = jimp_resize(&cropped, img_w, img_h);

    let channel_size = img_w * img_h;
    let mut float_data = vec![0f32; img_c * channel_size];

    for c in 0..img_c {
        let channel_offset = c * channel_size;
        for y in 0..resized.h {
            for x in 0..resized.w {
                let src_idx = (y * resized.w + x) * 4 + c;
                let dst_idx = channel_offset + y * resized.w + x;
                float_data[dst_idx] = (resized.data[src_idx] as f32 / 255.0 - mean[c]) / std[c];
            }
        }
    }

    Ok((float_data, (img_h, img_w)))
}

/// type=single：单图旋转角度。
pub fn single(bg_base64: &str) -> Result<RotateResult> {
    let pool = ROTATE.get()?;
    let (float_data, size) = preprocess(bg_base64)?;
    let [c, _, _] = config().rotate.shape;

    let out = pool.run_nchw(float_data, c, size.0, size.1)?;
    let cls_num = *out.dims.last().unwrap_or(&1) as usize;

    let mut max_idx = 0usize;
    let mut max_val = f32::NEG_INFINITY;
    for i in 0..cls_num.min(out.data.len()) {
        if out.data[i] > max_val {
            max_val = out.data[i];
            max_idx = i;
        }
    }

    let degree = (max_idx as f64 / cls_num as f64) * 360.0;
    if degree < 0.0 || degree == f64::INFINITY || degree.is_nan() {
        return Err(anyhow!("旋转角度匹配失败"));
    }
    if std::env::var("DEBUG_ROTATE_TOPK").is_ok() {
        let mut top: Vec<usize> = (0..cls_num.min(out.data.len())).collect();
        top.sort_by(|&a, &b| out.data[b].total_cmp(&out.data[a]));
        eprintln!(
            "DEBUG_ROTATE_TOPK {}",
            top.iter()
                .take(5)
                .map(|&i| format!("{}:{:.6}", i, out.data[i]))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    Ok(to_rotate_result(degree))
}

fn rotate_search<F: Fn(f64) -> f64 + Sync>(
    score_fn: F,
    minimize: bool,
    coarse_step: f64,
    fine_step: f64,
    fine_window: f64,
) -> (f64, f64) {
    let initial = if minimize {
        f64::MAX
    } else {
        f64::NEG_INFINITY
    };
    let mut best_angle = 0.0;
    let mut best_score = initial;

    let is_better = |score: f64, best: f64| {
        if minimize {
            score < best
        } else {
            score > best
        }
    };

    // 粗搜索：各角度打分互相独立，可并行计算；角度序列与串行循环一致，
    // 之后按原顺序取最优，平局判定（严格 < / >）与串行完全相同。
    let mut angles = Vec::new();
    let mut angle = 0.0;
    while angle < 360.0 {
        angles.push(angle);
        angle += coarse_step;
    }
    let scored: Vec<(f64, f64)> = angles
        .par_iter()
        .map(|&a| (a, score_fn(a)))
        .collect();
    for (a, score) in scored {
        if is_better(score, best_score) {
            best_score = score;
            best_angle = a;
        }
    }

    let mut angle = best_angle - fine_window;
    while angle <= best_angle + fine_window {
        let score = score_fn(angle);
        if is_better(score, best_score) {
            best_score = score;
            best_angle = angle;
        }
        angle += fine_step;
    }

    (best_angle, best_score)
}

/// type=nox：双图模板匹配（灰度 + 掩膜 CCORR_NORMED）。
pub fn double_nox(thumb_base64: &str, bg_base64: &str) -> Result<RotateResult> {
    let bg = cv::rgba_to_gray(&decode_base64_image(bg_base64)?);
    let thumb_rgba = decode_base64_image(thumb_base64)?;
    let thumb = cv::rgba_to_gray(&thumb_rgba);
    let mask = cv::alpha_mask(&thumb_rgba, 12);

    if thumb.w == 0 || thumb.h == 0 {
        return Err(anyhow!("图像加载失败"));
    }

    let x1 = (bg.w as i64 - thumb.w as i64) / 2;
    let y1 = (bg.h as i64 - thumb.h as i64) / 2;
    let roi_rgba = crop_gray_to_rgba(&bg, x1, y1, thumb.w, thumb.h);
    let roi = cv::rgba_to_gray(&roi_rgba);

    let (best_angle, best_score) = rotate_search(
        |angle| {
            let m = cv::rotation_matrix_2d(
                thumb.w as f64 / 2.0,
                thumb.h as f64 / 2.0,
                -angle,
                1.0,
            );
            let rotated = cv::warp_affine_linear(&thumb, &m, Border::Replicate, 0);
            let rotated_mask = cv::warp_affine_nearest(&mask, &m, 0);
            let result = cv::match_template_ccorr_normed_masked(&roi, &rotated, &rotated_mask);
            if result.is_empty() {
                return f64::NEG_INFINITY;
            }
            let (_, _, max_v, _) = cv::min_max_loc(&result, (roi.w - rotated.w + 1).max(1));
            max_v as f64
        },
        false,
        5.0,
        1.0,
        5.0,
    );

    if best_score < 0.0 || best_score == f64::INFINITY || best_score.is_nan() {
        return Err(anyhow!("旋转角度匹配失败"));
    }

    Ok(to_rotate_result(best_angle))
}

fn crop_gray_to_rgba(src: &Gray, x: i64, y: i64, w: usize, h: usize) -> Rgba {
    let mut out = vec![0u8; w * h * 4];
    for dy in 0..h {
        let sy = y + dy as i64;
        if sy < 0 || sy >= src.h as i64 {
            continue;
        }
        for dx in 0..w {
            let sx = x + dx as i64;
            if sx < 0 || sx >= src.w as i64 {
                continue;
            }
            let v = src.data[sy as usize * src.w + sx as usize];
            let d = (dy * w + dx) * 4;
            out[d] = v;
            out[d + 1] = v;
            out[d + 2] = v;
            out[d + 3] = 255;
        }
    }
    Rgba::new(w, h, out)
}

/// type=tiktok：双圆环采样色彩匹配。
pub fn double_tiktok(thumb_base64: &str, bg_base64: &str) -> Result<RotateResult> {
    const RING_RADIUS_SCALE: f64 = 0.85;
    const RING_OFFSETS: [(f64, f64); 3] = [(-6.0, 6.0), (-4.0, 4.0), (-2.0, 2.0)];
    const RING_SAMPLES: usize = 180;

    let bg = decode_base64_image(bg_base64)?;
    let mut thumb = decode_base64_image(thumb_base64)?;

    if bg.w == 0 || bg.h == 0 {
        return Err(anyhow!("图像加载失败"));
    }

    if thumb.w != bg.w || thumb.h != bg.h {
        thumb = cv::resize_linear_rgba(&thumb, bg.w, bg.h);
    }

    let (w, h) = (bg.w, bg.h);
    let cx = w as f64 / 2.0;
    let cy = h as f64 / 2.0;
    let radius = (w.min(h) as f64 / 2.0) * RING_RADIUS_SCALE;

    let mut points: Vec<(usize, usize, usize, usize)> = Vec::new();
    for (inner_off, outer_off) in RING_OFFSETS {
        for i in 0..RING_SAMPLES {
            let theta = 2.0 * std::f64::consts::PI * i as f64 / RING_SAMPLES as f64;
            let (sin, cos) = theta.sin_cos();
            let ix = cx + (radius + inner_off) * cos;
            let iy = cy + (radius + inner_off) * sin;
            let ox = cx + (radius + outer_off) * cos;
            let oy = cy + (radius + outer_off) * sin;

            if ix >= 0.0
                && ix < w as f64
                && iy >= 0.0
                && iy < h as f64
                && ox >= 0.0
                && ox < w as f64
                && oy >= 0.0
                && oy < h as f64
            {
                points.push((
                    ix.round() as usize,
                    iy.round() as usize,
                    ox.round() as usize,
                    oy.round() as usize,
                ));
            }
        }
    }

    if points.is_empty() {
        return Err(anyhow!("圆环采样点计算失败"));
    }

    let inner_points: Vec<(usize, usize)> =
        points.iter().map(|&(ix, iy, _, _)| (ix, iy)).collect();

    let (best_angle, best_score) = rotate_search(
        |angle| {
            let m = cv::rotation_matrix_2d(w as f64 / 2.0, h as f64 / 2.0, -angle, 1.0);
            // 只在采样点处做双线性插值（与整图 warpAffine 位级一致），避免逐角度全图变换
            let rotated = cv::warp_affine_sample_rgba(&thumb, &m, &inner_points);

            let mut total = 0f64;
            let mut valid = 0usize;
            for (k, &(_, _, ox, oy)) in points.iter().enumerate() {
                let outer = (oy * w + ox) * 4;
                let px = &rotated[k];
                if px[3] == 0 || bg.data[outer + 3] == 0 {
                    continue;
                }
                let dr = px[0] as f64 - bg.data[outer] as f64;
                let dg = px[1] as f64 - bg.data[outer + 1] as f64;
                let db = px[2] as f64 - bg.data[outer + 2] as f64;
                total += (dr * dr + dg * dg + db * db).sqrt();
                valid += 1;
            }

            if valid > 0 {
                total / valid as f64
            } else {
                f64::MAX
            }
        },
        true,
        2.0,
        1.0,
        2.0,
    );

    if best_score < 0.0 || best_score == f64::INFINITY || best_score.is_nan() {
        return Err(anyhow!("旋转角度匹配失败"));
    }

    Ok(to_rotate_result(best_angle))
}

/// 统一入口（对齐 `solveRotateCaptcha`）。
pub fn solve(kind: &str, bg_base64: &str, thumb_base64: Option<&str>) -> Result<RotateResult> {
    init()?;
    match kind {
        "single" => single(bg_base64),
        "nox" => {
            let thumb = thumb_base64.ok_or_else(|| anyhow!("缺少 thumb 参数"))?;
            double_nox(thumb, bg_base64)
        }
        "tiktok" => {
            let thumb = thumb_base64.ok_or_else(|| anyhow!("缺少 thumb 参数"))?;
            double_tiktok(thumb, bg_base64)
        }
        _ => Err(anyhow!("不支持的识别类型")),
    }
}
