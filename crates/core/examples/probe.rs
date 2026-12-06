//! 调试探针：导出各阶段中间图像，便于与 OpenCV 逐层比对。
//! 用法：cargo run --release -p captcha_core --example probe -- <bg> <thumb> <outdir>

use captcha_core::cv;
use captcha_core::image::decode_bytes;

fn save_gray(path: &str, g: &cv::Gray) {
    let img: image::GrayImage =
        image::ImageBuffer::from_raw(g.w as u32, g.h as u32, g.data.clone()).unwrap();
    img.save(path).unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let bg_path = &args[1];
    let thumb_path = &args[2];
    let out = &args[3];
    std::fs::create_dir_all(out).unwrap();

    let bg = decode_bytes(&std::fs::read(bg_path).unwrap()).unwrap();
    let thumb = decode_bytes(&std::fs::read(thumb_path).unwrap()).unwrap();

    let bg_gray = cv::rgba_to_gray(&bg);
    let thumb_gray = cv::rgba_to_gray(&thumb);
    save_gray(&format!("{out}/bg_gray.png"), &bg_gray);
    save_gray(&format!("{out}/thumb_gray.png"), &thumb_gray);

    let bg_blur = cv::gaussian_blur_3(&bg_gray);
    let thumb_blur = cv::gaussian_blur_3(&thumb_gray);
    save_gray(&format!("{out}/bg_blur.png"), &bg_blur);
    save_gray(&format!("{out}/thumb_blur.png"), &thumb_blur);

    let bg_edge = cv::canny(&bg_blur, 100.0, 200.0);
    let thumb_edge = cv::canny(&thumb_blur, 100.0, 200.0);
    save_gray(&format!("{out}/bg_edge.png"), &bg_edge);
    save_gray(&format!("{out}/thumb_edge.png"), &thumb_edge);

    let (ksize, kernel) = cv::ellipse_kernel_5();
    let bg_dil = cv::dilate(&bg_edge, ksize, &kernel, 2);
    let thumb_dil = cv::dilate(&thumb_edge, ksize, &kernel, 2);
    save_gray(&format!("{out}/bg_dil.png"), &bg_dil);
    save_gray(&format!("{out}/thumb_dil.png"), &thumb_dil);

    let result = cv::match_template_ccoeff_normed(&bg_dil, &thumb_dil);
    let rw = bg_dil.w - thumb_dil.w + 1;
    let (min_v, min_loc, max_v, max_loc) = cv::min_max_loc(&result, rw);
    println!(
        "match: max={max_v} at {max_loc:?} min={min_v} at {min_loc:?} size={}x{}",
        rw,
        bg_dil.h - thumb_dil.h + 1
    );
}
