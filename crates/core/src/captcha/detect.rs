//! 目标检测（YOLO）+ 双图匈牙利匹配。

use anyhow::{anyhow, Result};
use serde::Serialize;

use crate::config::config;
use crate::cv;
use crate::image::{decode_base64_image, encode_png_data_uri, jimp_resize, Rgba};
use crate::ort::hungarian;

use super::ModelSlot;

static DETECT: ModelSlot = ModelSlot::new("detect");

#[derive(Debug, Clone, Copy, Serialize)]
pub struct Coord {
    pub x1: i64,
    pub y1: i64,
    pub x2: i64,
    pub y2: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct DetectItem {
    pub target: String,
    pub coordinate: Coord,
}

pub fn init() -> Result<()> {
    DETECT.get().map(|_| ())
}

fn preprocess(base64: &str) -> Result<(Vec<f32>, f64, (usize, usize), (usize, usize))> {
    let conf = config();
    let [img_c, img_h, img_w] = conf.detect.shape;
    let (mean, std) = (conf.detect.mean, conf.detect.std);

    let img = decode_base64_image(base64)?;
    let (raw_w, raw_h) = (img.w, img.h);
    if raw_w == 0 || raw_h == 0 {
        return Err(anyhow!("invalid image"));
    }

    let ratio = (img_w as f64 / raw_w as f64).min(img_h as f64 / raw_h as f64);
    let resized_w = (raw_w as f64 * ratio).round().max(1.0) as usize;
    let resized_h = (raw_h as f64 * ratio).round().max(1.0) as usize;
    let resized = jimp_resize(&img, resized_w, resized_h);

    let channel_size = img_w * img_h;
    let mut float_data = vec![0f32; img_c * channel_size];

    for c in 0..img_c {
        let channel_offset = c * channel_size;
        let src_channel = img_c - 1 - c; // BGR
        let pad = (114.0 - mean[c]) / std[c];
        for v in float_data[channel_offset..channel_offset + channel_size].iter_mut() {
            *v = pad;
        }
        for y in 0..resized.h {
            for x in 0..resized.w {
                let src_idx = (y * resized.w + x) * 4 + src_channel;
                let dst_idx = channel_offset + y * img_w + x;
                float_data[dst_idx] = (resized.data[src_idx] as f32 - mean[c]) / std[c];
            }
        }
    }

    Ok((
        float_data,
        ratio,
        (img_h, img_w),
        (raw_w, raw_h),
    ))
}

fn anchor_decode(output: &[f32], dims: &[i64], img_size: (usize, usize)) -> (Vec<[f32; 4]>, Vec<f32>, Vec<Vec<f32>>) {
    let num_anchors = dims[1] as usize;
    let ch = dims[2] as usize;
    let (img_h, img_w) = img_size;

    let strides = [8usize, 16, 32];
    let mut grids_x: Vec<usize> = Vec::new();
    let mut grids_y: Vec<usize> = Vec::new();
    let mut strides_flat: Vec<usize> = Vec::new();

    for stride in strides {
        let hsize = img_h / stride;
        let wsize = img_w / stride;
        for y in 0..hsize {
            for x in 0..wsize {
                grids_x.push(x);
                grids_y.push(y);
                strides_flat.push(stride);
            }
        }
    }

    let mut boxes = Vec::with_capacity(num_anchors);
    let mut scores = Vec::with_capacity(num_anchors);
    let mut raw_scores = Vec::with_capacity(num_anchors);

    for i in 0..num_anchors {
        let base = i * ch;
        let (gx, gy, stride) = match (grids_x.get(i), grids_y.get(i), strides_flat.get(i)) {
            (Some(gx), Some(gy), Some(s)) => (*gx as f32, *gy as f32, *s as f32),
            _ => continue,
        };

        let cx = (output[base] + gx) * stride;
        let cy = (output[base + 1] + gy) * stride;
        let bw = output[base + 2].exp() * stride;
        let bh = output[base + 3].exp() * stride;

        let obj = output[base + 4];
        let cls: Vec<f32> = (5..ch).map(|c| obj * output[base + c]).collect();

        boxes.push([cx, cy, bw, bh]);
        scores.push(obj);
        raw_scores.push(cls);
    }

    (boxes, scores, raw_scores)
}

fn nms(boxes: &[[f64; 4]], scores: &[f64], nms_thr: f64) -> Vec<usize> {
    if boxes.is_empty() {
        return Vec::new();
    }

    let areas: Vec<f64> = boxes
        .iter()
        .map(|b| (b[2] - b[0] + 1.0) * (b[3] - b[1] + 1.0))
        .collect();

    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|a, b| scores[*b].partial_cmp(&scores[*a]).unwrap_or(std::cmp::Ordering::Equal));

    let mut keep = Vec::new();
    while !order.is_empty() {
        let i = order[0];
        keep.push(i);
        if order.len() == 1 {
            break;
        }

        let rest: Vec<usize> = order[1..].to_vec();
        let mut new_order = Vec::new();

        for &idx in &rest {
            let xx1 = boxes[i][0].max(boxes[idx][0]);
            let yy1 = boxes[i][1].max(boxes[idx][1]);
            let xx2 = boxes[i][2].min(boxes[idx][2]);
            let yy2 = boxes[i][3].min(boxes[idx][3]);

            let w = (xx2 - xx1 + 1.0).max(0.0);
            let h = (yy2 - yy1 + 1.0).max(0.0);
            let inter = w * h;
            let ovr = inter / (areas[i] + areas[idx] - inter);

            if ovr <= nms_thr {
                new_order.push(idx);
            }
        }

        order = new_order;
    }

    keep
}

fn get_bbox(
    output: &[f32],
    dims: &[i64],
    img_size: (usize, usize),
    ratio: f64,
    nms_thr: f64,
    score_thr: f64,
) -> Vec<[i64; 4]> {
    let (raw_boxes, _obj, cls_scores) = anchor_decode(output, dims, img_size);

    // 每个 anchor 的最高类别分
    let mut max_scores = Vec::with_capacity(cls_scores.len());
    for cls in &cls_scores {
        max_scores.push(cls.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64);
    }

    let mut boxes_xyxy = Vec::with_capacity(raw_boxes.len());
    let mut valid_scores = Vec::new();
    let mut valid_boxes: Vec<[f64; 4]> = Vec::new();

    for (i, b) in raw_boxes.iter().enumerate() {
        let x1 = (b[0] as f64 - b[2] as f64 / 2.0) / ratio;
        let y1 = (b[1] as f64 - b[3] as f64 / 2.0) / ratio;
        let x2 = (b[0] as f64 + b[2] as f64 / 2.0) / ratio;
        let y2 = (b[1] as f64 + b[3] as f64 / 2.0) / ratio;
        boxes_xyxy.push([x1, y1, x2, y2]);

        if max_scores[i] > score_thr {
            valid_boxes.push([x1, y1, x2, y2]);
            valid_scores.push(max_scores[i]);
        }
    }

    let _ = boxes_xyxy;

    if valid_boxes.is_empty() {
        return Vec::new();
    }

    let keep = nms(&valid_boxes, &valid_scores, nms_thr);

    keep.iter()
        .map(|&idx| {
            let d = valid_boxes[idx];
            [
                (0.0f64).max(d[0].floor()) as i64,
                (0.0f64).max(d[1].floor()) as i64,
                d[2].ceil() as i64,
                d[3].ceil() as i64,
            ]
        })
        .collect()
}

fn detect_boxes(base64: &str) -> Result<Vec<Coord>> {
    let pool = DETECT.get()?;
    let (float_data, ratio, size, raw_size) = preprocess(base64)?;
    let [c, h, w] = config().detect.shape;

    let out = pool.run_nchw(float_data, c, h, w)?;
    let boxes = get_bbox(&out.data, &out.dims, size, ratio, 0.45, 0.1);

    let x_max = raw_size.0 as i64 - 1;
    let y_max = raw_size.1 as i64 - 1;

    Ok(boxes
        .into_iter()
        .map(|b| Coord {
            x1: b[0],
            y1: b[1],
            x2: b[2].min(x_max),
            y2: b[3].min(y_max),
        })
        .collect())
}

fn crop_regions(base64: &str, boxes: &[Coord]) -> Result<Vec<DetectItem>> {
    let img = decode_base64_image(base64)?;
    let mut out = Vec::new();

    for b in boxes {
        let w = b.x2 - b.x1;
        let h = b.y2 - b.y1;
        if w <= 0 || h <= 0 {
            continue;
        }
        let cropped: Rgba = img.crop(b.x1, b.y1, w as usize, h as usize);
        out.push(DetectItem {
            target: encode_png_data_uri(&cropped)?,
            coordinate: *b,
        });
    }

    Ok(out)
}

/// type=detect：单图目标检测。
pub fn detect(bg_base64: &str) -> Result<Vec<DetectItem>> {
    let boxes = detect_boxes(bg_base64)?;
    crop_regions(bg_base64, &boxes)
}

fn box_area(b: &Coord) -> f64 {
    ((b.x2 - b.x1) * (b.y2 - b.y1)) as f64
}

fn match_boxes(thumb: &[Coord], bg: &[Coord]) -> Vec<Coord> {
    if thumb.is_empty() || bg.is_empty() {
        return Vec::new();
    }

    let mut cost = Vec::with_capacity(thumb.len());
    for t in thumb {
        let mut row = Vec::with_capacity(bg.len());
        for b in bg {
            let ta = box_area(t);
            let ba = box_area(b);
            let area_cost = if ta > 0.0 && ba > 0.0 {
                (ta - ba).abs() / ta.max(ba)
            } else {
                1.0
            };

            let tw = (t.x2 - t.x1) as f64;
            let th = (t.y2 - t.y1) as f64;
            let bw = (b.x2 - b.x1) as f64;
            let bh = (b.y2 - b.y1) as f64;
            let tr = if tw > 0.0 { th / tw } else { 0.0 };
            let br = if bw > 0.0 { bh / bw } else { 0.0 };
            let aspect_cost = if tr > 0.0 && br > 0.0 {
                (tr - br).abs() / tr.max(br)
            } else {
                1.0
            };

            row.push(area_cost + aspect_cost);
        }
        cost.push(row);
    }

    let result = hungarian(&cost);
    let mut out = Vec::new();
    for (i, t) in thumb.iter().enumerate() {
        let _ = t;
        let j = result.assignment[i];
        if j >= 0 && (j as usize) < bg.len() {
            out.push(bg[j as usize]);
        }
    }
    out
}

/// type=match：参考图与背景图匈牙利匹配。
pub fn match_thumb(thumb_base64: &str, bg_base64: &str) -> Result<Vec<DetectItem>> {
    let thumb_boxes = detect_boxes(thumb_base64)?;
    let bg_boxes = detect_boxes(bg_base64)?;
    let matched = match_boxes(&thumb_boxes, &bg_boxes);
    crop_regions(bg_base64, &matched)
}

#[allow(dead_code)]
fn _unused(_: &cv::Gray) {}
