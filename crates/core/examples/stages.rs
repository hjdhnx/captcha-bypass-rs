use captcha_core::cv;
use captcha_core::image::decode_bytes;
use std::time::Instant;

fn main() {
    let bg_bytes = std::fs::read("/tmp/cb-test/slide/bg3.png").unwrap();
    let th_bytes = std::fs::read("/tmp/cb-test/slide/thumb3.png").unwrap();
    let t = Instant::now();
    let bg = decode_bytes(&bg_bytes).unwrap();
    let th = decode_bytes(&th_bytes).unwrap();
    println!("decode {:?}", t.elapsed());

    let t = Instant::now();
    let g1 = cv::rgba_to_gray(&bg);
    let g2 = cv::rgba_to_gray(&th);
    println!("gray {:?}", t.elapsed());

    let t = Instant::now();
    let b1 = cv::gaussian_blur_3(&g1);
    let b2 = cv::gaussian_blur_3(&g2);
    println!("blur {:?}", t.elapsed());

    let t = Instant::now();
    let e1 = cv::canny(&b1, 100.0, 200.0);
    let e2 = cv::canny(&b2, 100.0, 200.0);
    println!("canny {:?}", t.elapsed());

    let t = Instant::now();
    let (k, kern) = cv::ellipse_kernel_5();
    let d1 = cv::dilate(&e1, k, &kern, 2);
    let d2 = cv::dilate(&e2, k, &kern, 2);
    println!("dilate {:?}", t.elapsed());

    let t = Instant::now();
    let r = cv::match_template_ccoeff_normed(&d1, &d2);
    println!("match {:?}", t.elapsed());
    let rw = d1.w - d2.w + 1;
    println!("loc {:?}", cv::min_max_loc(&r, rw).3);
}
