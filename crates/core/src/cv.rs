//! 纯 Rust 实现的 OpenCV 等价算子（仅覆盖本项目用到的部分）。

use crate::image::Rgba;
use rayon::prelude::*;

/// 单通道 8U 图像。
#[derive(Clone)]
pub struct Gray {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

impl Gray {
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            data: vec![0; w * h],
        }
    }

    #[inline]
    pub fn at(&self, x: usize, y: usize) -> u8 {
        self.data[y * self.w + x]
    }
}

/// OpenCV `COLOR_RGBA2GRAY`（浮点系数 0.299/0.587/0.114，四舍五入）。
pub fn rgba_to_gray(src: &Rgba) -> Gray {
    let mut out = Gray::new(src.w, src.h);
    for i in 0..(src.w * src.h) {
        let p = i * 4;
        let r = src.data[p] as f64;
        let g = src.data[p + 1] as f64;
        let b = src.data[p + 2] as f64;
        let y = r * 0.299 + g * 0.587 + b * 0.114;
        out.data[i] = (y + 0.5).floor().clamp(0.0, 255.0) as u8;
    }
    out
}

/// 提取 alpha 通道并按阈值二值化（对齐 `b64ImgToAlphaMask`）。
pub fn alpha_mask(src: &Rgba, thresh: u8) -> Gray {
    let mut out = Gray::new(src.w, src.h);
    for i in 0..(src.w * src.h) {
        let a = src.data[i * 4 + 3];
        out.data[i] = if a as i32 > thresh as i32 { 255 } else { 0 };
    }
    out
}

/// 3x3 高斯模糊（OpenCV `GaussianBlur(Size(3,3), 0)` 等价实现）。
///
/// OpenCV 在 sigma=0、ksize=3 时使用二项式核 `[1,2,1]⊗[1,2,1]/16`，
/// 横向结果保存在 16bit 中间缓冲（不取整），纵向汇总后统一四舍五入。
pub fn gaussian_blur_3(src: &Gray) -> Gray {
    let (w, h) = (src.w, src.h);
    let mut out = Gray::new(w, h);
    if w < 2 || h < 2 {
        out.data.copy_from_slice(&src.data);
        return out;
    }

    let mut tmp = vec![0i32; w * h];
    for y in 0..h {
        for x in 0..w {
            let xm = if x == 0 { 1 } else { x - 1 };
            let xp = if x + 1 >= w { w - 2 } else { x + 1 };
            tmp[y * w + x] = src.at(xm, y) as i32
                + 2 * src.at(x, y) as i32
                + src.at(xp, y) as i32;
        }
    }

    for y in 0..h {
        let ym = if y == 0 { 1 } else { y - 1 };
        let yp = if y + 1 >= h { h - 2 } else { y + 1 };
        for x in 0..w {
            let s = tmp[ym * w + x] + 2 * tmp[y * w + x] + tmp[yp * w + x];
            out.data[y * w + x] = (((s + 8) >> 4).clamp(0, 255)) as u8;
        }
    }

    out
}

/// Canny 边缘检测：逐位复刻 OpenCV 4.x 的 `canny_calc_magnitude` / `canny_nms_row`。
pub fn canny(src: &Gray, low: f64, high: f64) -> Gray {
    let (w, h) = (src.w, src.h);
    let mut out = Gray::new(w, h);
    if w < 2 || h < 2 {
        return out;
    }

    let low = low.floor() as i32;
    let high = high.floor() as i32;
    const TG22: i32 = 13573;

    // Sobel（aperture=3, BORDER_REPLICATE, 16S）
    let mut dx = vec![0i32; w * h];
    let mut dy = vec![0i32; w * h];
    for y in 0..h {
        let ym = if y == 0 { 0 } else { y - 1 };
        let yp = if y + 1 >= h { h - 1 } else { y + 1 };
        for x in 0..w {
            let xm = if x == 0 { 0 } else { x - 1 };
            let xp = if x + 1 >= w { w - 1 } else { x + 1 };

            let tl = src.at(xm, ym) as i32;
            let tc = src.at(x, ym) as i32;
            let tr = src.at(xp, ym) as i32;
            let ml = src.at(xm, y) as i32;
            let mr = src.at(xp, y) as i32;
            let bl = src.at(xm, yp) as i32;
            let bc = src.at(x, yp) as i32;
            let br = src.at(xp, yp) as i32;

            dx[y * w + x] = (tr + 2 * mr + br) - (tl + 2 * ml + bl);
            dy[y * w + x] = (bl + 2 * bc + br) - (tl + 2 * tc + tr);
        }
    }

    // 幅值：L1（|dx| + |dy|）
    let mut mag = vec![0i32; w * h];
    for i in 0..(w * h) {
        mag[i] = dx[i].abs() + dy[i].abs();
    }

    // map: 0 待定, 1 非边缘, 2 强边缘
    let mut map = vec![1u8; w * h];
    let mut stack: Vec<usize> = Vec::new();

    let get_mag = |x: i32, y: i32| -> i32 {
        if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
            0
        } else {
            mag[y as usize * w + x as usize]
        }
    };

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let m = mag[idx];
            if m <= low {
                continue;
            }

            let xs = dx[idx];
            let ys = dy[idx];
            let ax = xs.abs();
            let ay = ys.abs() << 15;

            let tg22x = ax * TG22;
            let keep = if ay < tg22x {
                m > get_mag(x as i32 - 1, y as i32) && m >= get_mag(x as i32 + 1, y as i32)
            } else {
                let tg67x = tg22x + (ax << 16);
                if ay > tg67x {
                    m > get_mag(x as i32, y as i32 - 1) && m >= get_mag(x as i32, y as i32 + 1)
                } else {
                    let s = if (xs ^ ys) < 0 { -1 } else { 1 };
                    m > get_mag(x as i32 - s, y as i32 - 1)
                        && m > get_mag(x as i32 + s, y as i32 + 1)
                }
            };

            if keep {
                if m > high {
                    map[idx] = 2;
                    stack.push(idx);
                } else {
                    map[idx] = 0;
                }
            }
        }
    }

    // 滞后连接
    while let Some(idx) = stack.pop() {
        let x = (idx % w) as i32;
        let y = (idx / w) as i32;
        for (dxo, dyo) in [
            (-1, -1),
            (0, -1),
            (1, -1),
            (-1, 0),
            (1, 0),
            (-1, 1),
            (0, 1),
            (1, 1),
        ] {
            let nx = x + dxo;
            let ny = y + dyo;
            if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                continue;
            }
            let nidx = ny as usize * w + nx as usize;
            if map[nidx] == 0 {
                map[nidx] = 2;
                stack.push(nidx);
            }
        }
    }

    for i in 0..(w * h) {
        out.data[i] = if map[i] == 2 { 255 } else { 0 };
    }

    out
}

/// OpenCV `getStructuringElement(MORPH_ELLIPSE, (5,5))`。
pub fn ellipse_kernel_5() -> (usize, Vec<u8>) {
    let size = 5usize;
    let r = (size / 2) as f64;
    let mut kernel = vec![0u8; size * size];
    for i in 0..size {
        let dy = i as f64 - r;
        if dy.abs() <= r {
            let dx = ((r * r - dy * dy) / (r * r)).sqrt() * r;
            let dx = dx.round() as i64;
            for j in (r as i64 - dx)..=(r as i64 + dx) {
                if j >= 0 && (j as usize) < size {
                    kernel[i * size + j as usize] = 1;
                }
            }
        }
    }
    (size, kernel)
}

/// 膨胀（BORDER_CONSTANT 最小值语义，边界外忽略）。
///
/// 通过给图像加 2 像素零边框消除内层循环的边界判断，便于向量化。
pub fn dilate(src: &Gray, kernel_size: usize, kernel: &[u8], iterations: usize) -> Gray {
    let (w, h) = (src.w, src.h);
    let radius = kernel_size / 2;
    let mut cur = src.clone();

    for _ in 0..iterations {
        // 带边框的输入缓冲
        let pw = w + 2 * radius;
        let ph = h + 2 * radius;
        let mut padded = vec![0u8; pw * ph];
        for y in 0..h {
            let src_start = y * w;
            let dst_start = (y + radius) * pw + radius;
            padded[dst_start..dst_start + w].copy_from_slice(&cur.data[src_start..src_start + w]);
        }

        // 预先把每行核的非零区间压成 (start, end)，内层可直接对连续切片求最大值
        let spans: Vec<(usize, usize)> = (0..kernel_size)
            .map(|ky| {
                let first = (0..kernel_size)
                    .find(|kx| kernel[ky * kernel_size + *kx] != 0)
                    .unwrap_or(0);
                let last = (0..kernel_size)
                    .rev()
                    .find(|kx| kernel[ky * kernel_size + *kx] != 0)
                    .unwrap_or(first);
                (first, last)
            })
            .collect();

        let next = Gray {
            w,
            h,
            data: (0..h)
                .into_par_iter()
                .flat_map_iter(|y| {
                    let mut row = vec![0u8; w];
                    for x in 0..w {
                        let mut best = 0u8;
                        for (ky, (start, end)) in spans.iter().enumerate() {
                            let row_off = (y + ky) * pw + x + start;
                            for v in &padded[row_off..=(y + ky) * pw + x + end] {
                                if *v > best {
                                    best = *v;
                                }
                            }
                        }
                        row[x] = best;
                    }
                    row
                })
                .collect(),
        };
        cur = next;
    }

    cur
}

/// 3x3 矩形核闭运算（dilate → erode）。
pub fn morph_close_rect3(src: &Gray) -> Gray {
    let dilated = morphology(src, true);
    morphology(&dilated, false)
}

fn morphology(src: &Gray, is_dilate: bool) -> Gray {
    let mut out = Gray::new(src.w, src.h);
    for y in 0..src.h {
        for x in 0..src.w {
            let mut best = if is_dilate { 0u8 } else { 255u8 };
            for ky in 0..3i64 {
                let sy = y as i64 + ky - 1;
                if sy < 0 || sy >= src.h as i64 {
                    continue;
                }
                for kx in 0..3i64 {
                    let sx = x as i64 + kx - 1;
                    if sx < 0 || sx >= src.w as i64 {
                        continue;
                    }
                    let v = src.data[sy as usize * src.w + sx as usize];
                    if is_dilate {
                        if v > best {
                            best = v;
                        }
                    } else if v < best {
                        best = v;
                    }
                }
            }
            out.data[y * src.w + x] = best;
        }
    }
    out
}

/// 绝对值差分。
pub fn absdiff(a: &Gray, b: &Gray) -> Gray {
    let mut out = Gray::new(a.w.min(b.w), a.h.min(b.h));
    for y in 0..out.h {
        for x in 0..out.w {
            let va = a.data[y * a.w + x] as i32;
            let vb = b.data[y * b.w + x] as i32;
            out.data[y * out.w + x] = (va - vb).unsigned_abs().min(255) as u8;
        }
    }
    out
}

/// 二值化（THRESH_BINARY）。
pub fn threshold_binary(src: &Gray, thresh: f64, max_val: f64) -> Gray {
    let mut out = Gray::new(src.w, src.h);
    for i in 0..src.data.len() {
        out.data[i] = if (src.data[i] as f64) > thresh {
            max_val as u8
        } else {
            0
        };
    }
    out
}

/// 二值图连通域（8 邻接）外接矩形，按面积取最大者，等价 `findContours(RETR_EXTERNAL)+boundingRect`。
pub fn largest_component_bbox(src: &Gray) -> Option<(i64, i64, i64, i64)> {
    let (w, h) = (src.w, src.h);
    let mut visited = vec![false; w * h];
    let mut best: Option<(i64, i64, i64, i64, i64)> = None;
    let mut stack: Vec<usize> = Vec::new();

    for start in 0..(w * h) {
        if visited[start] || src.data[start] == 0 {
            continue;
        }
        visited[start] = true;
        stack.clear();
        stack.push(start);

        let (mut min_x, mut min_y, mut max_x, mut max_y) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);

        while let Some(idx) = stack.pop() {
            let x = (idx % w) as i64;
            let y = (idx / w) as i64;
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);

            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x + dx;
                    let ny = y + dy;
                    if nx < 0 || ny < 0 || nx >= w as i64 || ny >= h as i64 {
                        continue;
                    }
                    let nidx = ny as usize * w + nx as usize;
                    if !visited[nidx] && src.data[nidx] != 0 {
                        visited[nidx] = true;
                        stack.push(nidx);
                    }
                }
            }
        }

        let bw = max_x - min_x + 1;
        let bh = max_y - min_y + 1;
        let area = bw * bh;
        if best.map(|(a, _, _, _, _)| area > a).unwrap_or(true) {
            best = Some((area, min_x, min_y, max_x, max_y));
        }
    }

    best.map(|(_, x1, y1, x2, y2)| (x1, y1, x2, y2))
}

/// 积分图（f64）。
struct Integral {
    w: usize,
    sum: Vec<f64>,
    sum2: Vec<f64>,
}

impl Integral {
    fn build(src: &Gray) -> Self {
        let (w, h) = (src.w, src.h);
        let mut sum = vec![0f64; (w + 1) * (h + 1)];
        let mut sum2 = vec![0f64; (w + 1) * (h + 1)];
        for y in 0..h {
            for x in 0..w {
                let v = src.data[y * w + x] as f64;
                sum[(y + 1) * (w + 1) + x + 1] = v + sum[y * (w + 1) + x + 1] + sum[(y + 1) * (w + 1) + x]
                    - sum[y * (w + 1) + x];
                sum2[(y + 1) * (w + 1) + x + 1] = v * v
                    + sum2[y * (w + 1) + x + 1]
                    + sum2[(y + 1) * (w + 1) + x]
                    - sum2[y * (w + 1) + x];
            }
        }
        Self { w, sum, sum2 }
    }

    /// 左上角 (x,y)、尺寸 (tw,th) 区域的 (sum, sum of squares)。
    fn rect(&self, x: usize, y: usize, tw: usize, th: usize) -> (f64, f64) {
        let stride = self.w + 1;
        let (x1, y1, x2, y2) = (x, y, x + tw, y + th);
        let get = |buf: &Vec<f64>| -> f64 {
            buf[y2 * stride + x2] - buf[y1 * stride + x2] - buf[y2 * stride + x1]
                + buf[y1 * stride + x1]
        };
        (get(&self.sum), get(&self.sum2))
    }
}

/// `TM_CCOEFF_NORMED`（无掩膜）。
///
/// 逐模板像素累加（连续内存访问，便于向量化），数值上等价于逐窗口求和。
/// AVX2 路径保持与标量路径完全一致的逐元素「乘后加」顺序，结果位级相同；
/// 行级并行（rayon）各输出像素相互独立，同样不改变累加顺序。
pub fn match_template_ccoeff_normed(bg: &Gray, tpl: &Gray) -> Vec<f32> {
    if bg.w < tpl.w || bg.h < tpl.h || tpl.w == 0 || tpl.h == 0 {
        return Vec::new();
    }
    let (bw, bh) = (bg.w, bg.h);
    let (tw, th) = (tpl.w, tpl.h);
    let rw = bw - tw + 1;
    let rh = bh - th + 1;

    let n = (tw * th) as f64;
    let tpl_sum: f64 = tpl.data.iter().map(|v| *v as f64).sum();
    let tpl_mean = tpl_sum / n;
    let tpl_centered: Vec<f64> = tpl.data.iter().map(|v| *v as f64 - tpl_mean).collect();
    let tpl_var: f64 = tpl_centered.iter().map(|v| v * v).sum();

    let integral = Integral::build(bg);

    // Σ(T * I)：f32 累积以启用 SIMD（结果仅用于 argmax 与置信度）
    let weights: Vec<(usize, usize, f32)> = (0..th)
        .flat_map(|ty| {
            (0..tw).filter_map(move |tx| {
                let weight = tpl.data[ty * tw + tx] as f32;
                (weight != 0.0).then_some((ty, tx, weight))
            })
        })
        .collect();

    let mut corr = vec![0f32; rw * rh];
    // 每个任务持有连续的输出行块，遍历全部模板像素 —— 无写冲突、无累加顺序变化
    let rows_per_task = rh.div_ceil(rayon::current_num_threads().max(1)).max(1);
    corr.par_chunks_mut(rows_per_task * rw)
        .enumerate()
        .for_each(|(ci, chunk)| {
            let y0 = ci * rows_per_task;
            let rows = chunk.len() / rw;
            for r in 0..rows {
                let y = y0 + r;
                let dst = &mut chunk[r * rw..r * rw + rw];
                for &(ty, tx, weight) in &weights {
                    let src_row = (y + ty) * bw + tx;
                    accumulate_row(dst, &bg.data[src_row..src_row + rw], weight);
                }
            }
        });

    let mut out = vec![0f32; rw * rh];
    for y in 0..rh {
        for x in 0..rw {
            let (isum, isum2) = integral.rect(x, y, tw, th);
            let ivar = isum2 - isum * isum / n;
            // Σ(T'·I) = Σ(T·I) - T̄·ΣI
            let num = corr[y * rw + x] as f64 - tpl_mean * isum;
            let denom = (tpl_var * ivar).max(0.0).sqrt();
            out[y * rw + x] = if denom > 1e-12 {
                (num / denom) as f32
            } else {
                0.0
            };
        }
    }

    out
}

/// 单行累加 `dst += weight * src`，AVX2 时 8 路浮点并行，与标量逐元素舍入一致。
fn accumulate_row(dst: &mut [f32], src: &[u8], weight: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: 已运行时检测 avx2；dst/src 等长且不重叠
            unsafe { accumulate_row_avx2(dst.as_mut_ptr(), src.as_ptr(), weight, dst.len()) };
            return;
        }
    }
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d += weight * (*s as f32);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_row_avx2(dst: *mut f32, src: *const u8, weight: f32, len: usize) {
    use std::arch::x86_64::*;
    let w8 = _mm256_set1_ps(weight);
    let mut i = 0;
    while i + 8 <= len {
        let bytes = _mm_loadl_epi64(src.add(i).cast::<__m128i>());
        let vi = _mm256_cvtepu8_epi32(bytes);
        let prod = _mm256_mul_ps(w8, _mm256_cvtepi32_ps(vi));
        let acc = _mm256_loadu_ps(dst.add(i));
        _mm256_storeu_ps(dst.add(i), _mm256_add_ps(acc, prod));
        i += 8;
    }
    for k in i..len {
        *dst.add(k) += weight * (*src.add(k) as f32);
    }
}

/// `TM_CCORR_NORMED`（带 8U 掩膜，mask 取 0/255）。
pub fn match_template_ccorr_normed_masked(bg: &Gray, tpl: &Gray, mask: &Gray) -> Vec<f32> {
    if bg.w < tpl.w || bg.h < tpl.h || tpl.w == 0 || tpl.h == 0 {
        return Vec::new();
    }
    let rw = bg.w - tpl.w + 1;
    let rh = bg.h - tpl.h + 1;
    let mut out = vec![0f32; rw * rh];

    for y in 0..rh {
        for x in 0..rw {
            let mut num = 0f64;
            let mut tsum2 = 0f64;
            let mut isum2 = 0f64;

            for ty in 0..tpl.h {
                let trow = ty * tpl.w;
                let brow = (y + ty) * bg.w + x;
                for tx in 0..tpl.w {
                    let m = mask.data[trow + tx];
                    if m == 0 {
                        continue;
                    }
                    let w = m as f64 / 255.0;
                    let t = tpl.data[trow + tx] as f64;
                    let v = bg.data[brow + tx] as f64;
                    num += t * v * w;
                    tsum2 += t * t * w;
                    isum2 += v * v * w;
                }
            }

            let denom = (tsum2 * isum2).max(0.0).sqrt();
            out[y * rw + x] = if denom > 1e-12 {
                (num / denom) as f32
            } else {
                0.0
            };
        }
    }

    out
}

/// `minMaxLoc`：返回 (min, min_loc, max, max_loc)。
pub fn min_max_loc(data: &[f32], w: usize) -> (f32, (usize, usize), f32, (usize, usize)) {
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut min_loc = (0usize, 0usize);
    let mut max_loc = (0usize, 0usize);

    for (i, v) in data.iter().enumerate() {
        if *v < min_v {
            min_v = *v;
            min_loc = (i % w, i / w);
        }
        if *v > max_v {
            max_v = *v;
            max_loc = (i % w, i / w);
        }
    }

    (min_v, min_loc, max_v, max_loc)
}

/// `getRotationMatrix2D`，返回 2x3 仿射矩阵。
pub fn rotation_matrix_2d(cx: f64, cy: f64, angle_deg: f64, scale: f64) -> [f64; 6] {
    let angle = angle_deg.to_radians();
    let alpha = scale * angle.cos();
    let beta = scale * angle.sin();
    [
        alpha,
        beta,
        (1.0 - alpha) * cx - beta * cy,
        -beta,
        alpha,
        beta * cx + (1.0 - alpha) * cy,
    ]
}

#[derive(Clone, Copy, PartialEq)]
pub enum Border {
    Replicate,
    Constant,
}

/// 仿射变换（INTER_LINEAR + 指定边界处理）。
pub fn warp_affine_linear(
    src: &Gray,
    m: &[f64; 6],
    border: Border,
    border_value: u8,
) -> Gray {
    let (w, h) = (src.w, src.h);
    let mut out = Gray::new(w, h);

    // 求逆（OpenCV invertAffineTransform）
    let det = m[0] * m[4] - m[1] * m[3];
    if det.abs() < f64::EPSILON {
        return out;
    }
    let inv_det = 1.0 / det;
    let a11 = m[4] * inv_det;
    let a12 = -m[1] * inv_det;
    let a13 = (m[1] * m[5] - m[4] * m[2]) * inv_det;
    let a21 = -m[3] * inv_det;
    let a22 = m[0] * inv_det;
    let a23 = (m[3] * m[2] - m[0] * m[5]) * inv_det;

    for y in 0..h {
        for x in 0..w {
            let fx = a11 * x as f64 + a12 * y as f64 + a13;
            let fy = a21 * x as f64 + a22 * y as f64 + a23;

            let v = sample_bilinear(src, fx, fy, border, border_value);
            out.data[y * w + x] = v;
        }
    }

    out
}

fn sample_bilinear(src: &Gray, fx: f64, fy: f64, border: Border, border_value: u8) -> u8 {    let x0 = fx.floor();
    let y0 = fy.floor();
    let fx_frac = fx - x0;
    let fy_frac = fy - y0;
    let x0 = x0 as i64;
    let y0 = y0 as i64;

    let fetch = |x: i64, y: i64| -> f64 {
        if x < 0 || y < 0 || x >= src.w as i64 || y >= src.h as i64 {
            match border {
                Border::Replicate => {
                    let cx = x.clamp(0, src.w as i64 - 1);
                    let cy = y.clamp(0, src.h as i64 - 1);
                    src.data[cy as usize * src.w + cx as usize] as f64
                }
                Border::Constant => border_value as f64,
            }
        } else {
            src.data[y as usize * src.w + x as usize] as f64
        }
    };

    let v00 = fetch(x0, y0);
    let v10 = fetch(x0 + 1, y0);
    let v01 = fetch(x0, y0 + 1);
    let v11 = fetch(x0 + 1, y0 + 1);

    let top = v00 * (1.0 - fx_frac) + v10 * fx_frac;
    let bottom = v01 * (1.0 - fx_frac) + v11 * fx_frac;
    let v = top * (1.0 - fy_frac) + bottom * fy_frac;

    v.round().clamp(0.0, 255.0) as u8
}

/// 仿射变换下的按点采样（RGBA）：只计算给定目标坐标处的双线性插值结果，
/// 与 [`warp_affine_linear_rgba`] 对同一整数坐标的输出位级一致。
pub fn warp_affine_sample_rgba(src: &Rgba, m: &[f64; 6], points: &[(usize, usize)]) -> Vec<[u8; 4]> {
    let (w, h) = (src.w, src.h);

    let det = m[0] * m[4] - m[1] * m[3];
    if det.abs() < f64::EPSILON {
        return vec![[0u8; 4]; points.len()];
    }
    let inv_det = 1.0 / det;
    let a11 = m[4] * inv_det;
    let a12 = -m[1] * inv_det;
    let a13 = (m[1] * m[5] - m[4] * m[2]) * inv_det;
    let a21 = -m[3] * inv_det;
    let a22 = m[0] * inv_det;
    let a23 = (m[3] * m[2] - m[0] * m[5]) * inv_det;

    points
        .iter()
        .map(|&(x, y)| {
            let fx = a11 * x as f64 + a12 * y as f64 + a13;
            let fy = a21 * x as f64 + a22 * y as f64 + a23;

            let x0 = fx.floor();
            let y0 = fy.floor();
            let fxx = fx - x0;
            let fyy = fy - y0;
            let x0 = x0 as i64;
            let y0 = y0 as i64;

            let mut acc = [0f64; 4];
            for (dy, wy) in [(0i64, 1.0 - fyy), (1, fyy)] {
                for (dx, wx) in [(0i64, 1.0 - fxx), (1, fxx)] {
                    let sx = x0 + dx;
                    let sy = y0 + dy;
                    let weight = wx * wy;
                    if weight == 0.0 {
                        continue;
                    }
                    if sx < 0 || sy < 0 || sx >= w as i64 || sy >= h as i64 {
                        continue;
                    }
                    let p = (sy as usize * w + sx as usize) * 4;
                    for c in 0..4 {
                        acc[c] += src.data[p + c] as f64 * weight;
                    }
                }
            }

            let mut px = [0u8; 4];
            for c in 0..4 {
                px[c] = acc[c].round().clamp(0.0, 255.0) as u8;
            }
            px
        })
        .collect()
}

/// 仿射变换（RGBA，INTER_LINEAR，常量边界）。
pub fn warp_affine_linear_rgba(src: &Rgba, m: &[f64; 6]) -> Rgba {
    let (w, h) = (src.w, src.h);
    let mut out = vec![0u8; w * h * 4];

    let det = m[0] * m[4] - m[1] * m[3];
    if det.abs() < f64::EPSILON {
        return Rgba::new(w, h, out);
    }
    let inv_det = 1.0 / det;
    let a11 = m[4] * inv_det;
    let a12 = -m[1] * inv_det;
    let a13 = (m[1] * m[5] - m[4] * m[2]) * inv_det;
    let a21 = -m[3] * inv_det;
    let a22 = m[0] * inv_det;
    let a23 = (m[3] * m[2] - m[0] * m[5]) * inv_det;

    for y in 0..h {
        for x in 0..w {
            let fx = a11 * x as f64 + a12 * y as f64 + a13;
            let fy = a21 * x as f64 + a22 * y as f64 + a23;

            let x0 = fx.floor();
            let y0 = fy.floor();
            let fxx = fx - x0;
            let fyy = fy - y0;
            let x0 = x0 as i64;
            let y0 = y0 as i64;

            let mut acc = [0f64; 4];
            for (dy, wy) in [(0i64, 1.0 - fyy), (1, fyy)] {
                for (dx, wx) in [(0i64, 1.0 - fxx), (1, fxx)] {
                    let sx = x0 + dx;
                    let sy = y0 + dy;
                    let weight = wx * wy;
                    if weight == 0.0 {
                        continue;
                    }
                    if sx < 0 || sy < 0 || sx >= w as i64 || sy >= h as i64 {
                        continue;
                    }
                    let p = (sy as usize * w + sx as usize) * 4;
                    for c in 0..4 {
                        acc[c] += src.data[p + c] as f64 * weight;
                    }
                }
            }

            let d = (y * w + x) * 4;
            for c in 0..4 {
                out[d + c] = acc[c].round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    Rgba::new(w, h, out)
}

/// OpenCV `resize(INTER_LINEAR)`（RGBA）。
pub fn resize_linear_rgba(src: &Rgba, dst_w: usize, dst_h: usize) -> Rgba {
    if src.w == dst_w && src.h == dst_h {
        return src.clone();
    }
    let mut out = vec![0u8; dst_w * dst_h * 4];
    let scale_x = src.w as f64 / dst_w as f64;
    let scale_y = src.h as f64 / dst_h as f64;

    for y in 0..dst_h {
        let fy = (y as f64 + 0.5) * scale_y - 0.5;
        let fy = fy.clamp(0.0, (src.h as f64 - 1.0).max(0.0));
        for x in 0..dst_w {
            let fx = (x as f64 + 0.5) * scale_x - 0.5;
            let fx = fx.clamp(0.0, (src.w as f64 - 1.0).max(0.0));

            let x0 = fx.floor() as usize;
            let y0 = fy.floor() as usize;
            let x1 = (x0 + 1).min(src.w - 1);
            let y1 = (y0 + 1).min(src.h - 1);
            let wx = fx - x0 as f64;
            let wy = fy - y0 as f64;

            let d = (y * dst_w + x) * 4;
            for c in 0..4 {
                let p00 = src.data[(y0 * src.w + x0) * 4 + c] as f64;
                let p10 = src.data[(y0 * src.w + x1) * 4 + c] as f64;
                let p01 = src.data[(y1 * src.w + x0) * 4 + c] as f64;
                let p11 = src.data[(y1 * src.w + x1) * 4 + c] as f64;
                let top = p00 * (1.0 - wx) + p10 * wx;
                let bottom = p01 * (1.0 - wx) + p11 * wx;
                let v = top * (1.0 - wy) + bottom * wy;
                out[d + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    Rgba::new(dst_w, dst_h, out)
}

/// 仿射变换（INTER_NEAREST，常量边界 0），用于掩膜旋转。
pub fn warp_affine_nearest(src: &Gray, m: &[f64; 6], border_value: u8) -> Gray {
    let (w, h) = (src.w, src.h);
    let mut out = Gray::new(w, h);

    let det = m[0] * m[4] - m[1] * m[3];
    if det.abs() < f64::EPSILON {
        return out;
    }
    let inv_det = 1.0 / det;
    let a11 = m[4] * inv_det;
    let a12 = -m[1] * inv_det;
    let a13 = (m[1] * m[5] - m[4] * m[2]) * inv_det;
    let a21 = -m[3] * inv_det;
    let a22 = m[0] * inv_det;
    let a23 = (m[3] * m[2] - m[0] * m[5]) * inv_det;

    for y in 0..h {
        for x in 0..w {
            let fx = a11 * x as f64 + a12 * y as f64 + a13;
            let fy = a21 * x as f64 + a22 * y as f64 + a23;
            let sx = fx.round() as i64;
            let sy = fy.round() as i64;
            out.data[y * w + x] = if sx < 0 || sy < 0 || sx >= w as i64 || sy >= h as i64 {
                border_value
            } else {
                src.data[sy as usize * w + sx as usize]
            };
        }
    }

    out
}
