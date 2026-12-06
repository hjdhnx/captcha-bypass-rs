//! 滑块验证码：模板匹配（match）与差异比对（compare）。

use anyhow::{anyhow, Result};
use serde::Serialize;

use crate::cv;
use crate::image::decode_base64_image;

#[derive(Debug, Clone, Serialize)]
pub struct SlideResult {
    pub x: i64,
    pub y: i64,
}

pub fn init() -> Result<()> {
    Ok(())
}

/// type=match：灰度 → 高斯模糊 → Canny → 膨胀 → TM_CCOEFF_NORMED。
pub fn match_slide(thumb_base64: &str, bg_base64: &str) -> Result<SlideResult> {
    let bg = cv::rgba_to_gray(&decode_base64_image(bg_base64)?);
    let thumb = cv::rgba_to_gray(&decode_base64_image(thumb_base64)?);

    if bg.w == 0 || bg.h == 0 || thumb.w == 0 || thumb.h == 0 {
        return Err(anyhow!("图像加载失败"));
    }

    let blur_thumb = cv::gaussian_blur_3(&thumb);
    let blur_bg = cv::gaussian_blur_3(&bg);

    let edge_thumb = cv::canny(&blur_thumb, 100.0, 200.0);
    let edge_bg = cv::canny(&blur_bg, 100.0, 200.0);

    let (ksize, kernel) = cv::ellipse_kernel_5();
    let edge_thumb = cv::dilate(&edge_thumb, ksize, &kernel, 2);
    let edge_bg = cv::dilate(&edge_bg, ksize, &kernel, 2);

    let result = cv::match_template_ccoeff_normed(&edge_bg, &edge_thumb);
    if result.is_empty() {
        return Err(anyhow!("模板匹配失败"));
    }
    let rw = edge_bg.w - edge_thumb.w + 1;
    let (_, _, _, max_loc) = cv::min_max_loc(&result, rw);

    Ok(SlideResult {
        x: max_loc.0 as i64,
        y: max_loc.1 as i64,
    })
}

/// type=compare：差分 → 二值化 → 闭运算 → 最大连通域外接矩形。
pub fn compare_slide(thumb_base64: &str, bg_base64: &str) -> Result<SlideResult> {
    let bg = cv::rgba_to_gray(&decode_base64_image(bg_base64)?);
    let thumb = cv::rgba_to_gray(&decode_base64_image(thumb_base64)?);

    if bg.w == 0 || bg.h == 0 || thumb.w == 0 || thumb.h == 0 {
        return Err(anyhow!("图像加载失败"));
    }

    let diff = cv::absdiff(&thumb, &bg);
    let thresh = cv::threshold_binary(&diff, 50.0, 255.0);
    let morph = cv::morph_close_rect3(&thresh);

    match cv::largest_component_bbox(&morph) {
        Some((x1, y1, _, _)) => Ok(SlideResult { x: x1, y: y1 }),
        None => Ok(SlideResult { x: 0, y: 0 }),
    }
}

/// 统一入口（对齐 `solveSlideCaptcha`）。
pub fn solve(kind: &str, thumb_base64: &str, bg_base64: &str) -> Result<SlideResult> {
    match kind {
        "match" => match_slide(thumb_base64, bg_base64),
        "compare" => compare_slide(thumb_base64, bg_base64),
        _ => Err(anyhow!("不支持的识别类型")),
    }
}
