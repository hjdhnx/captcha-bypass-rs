//! CLI 子命令（对齐 `packages/cli`）。

use clap::{Arg, Command};

use captcha_core::api::{
    solve_detection, solve_ocr, solve_rotate, solve_slide, DetectInput, OcrInput, RotateInput,
    SlideInput,
};
use captcha_core::response::{fail, get_health, success};

fn print_json<T: serde::Serialize>(value: &T) {
    match serde_json::to_string_pretty(value) {
        Ok(s) => println!("{s}"),
        Err(_) => println!("{{}}"),
    }
}

fn run<F, T>(label: &str, solver: F)
where
    F: FnOnce() -> anyhow::Result<T>,
    T: serde::Serialize,
{
    match solver() {
        Ok(data) => print_json(&success(data)),
        Err(err) => {
            let m = err.to_string();
            let msg = if m.is_empty() {
                format!("{label}失败")
            } else {
                m
            };
            print_json(&fail::<()>(msg));
        }
    }
}

fn build_captcha() -> Command {
    Command::new("captcha")
        .about("Captcha solver")
        .subcommand_required(true)
        .arg_required_else_help(true)
        .subcommand(
            Command::new("detect")
                .about("Detect objects in image, or match thumb against background")
                .arg(
                    Arg::new("type")
                        .long("type")
                        .value_name("type")
                        .required(true)
                        .help("detect|match (single-image detection / two-image Hungarian matching)"),
                )
                .arg(
                    Arg::new("bg")
                        .long("bg")
                        .value_name("image")
                        .required(true)
                        .help("image to detect, or background/candidate image for matching (path|URL|base64)"),
                )
                .arg(
                    Arg::new("thumb")
                        .long("thumb")
                        .value_name("image")
                        .help("reference image (required for type=match)"),
                ),
        )
        .subcommand(
            Command::new("ocr")
                .about("OCR character or math formula recognition")
                .arg(
                    Arg::new("type")
                        .long("type")
                        .value_name("type")
                        .required(true)
                        .help("text|math"),
                )
                .arg(
                    Arg::new("bg")
                        .long("bg")
                        .value_name("image")
                        .required(true)
                        .help("image to recognize (path|URL|base64)"),
                )
                .arg(
                    Arg::new("action")
                        .long("action")
                        .value_name("engine")
                        .default_value("onnx")
                        .help("ai|onnx (default onnx)"),
                )
                .arg(
                    Arg::new("range")
                        .long("range")
                        .value_name("chars")
                        .help("optional character set filter, e.g. '0123456789'"),
                ),
        )
        .subcommand(
            Command::new("rotate")
                .about("Rotation captcha solver")
                .arg(
                    Arg::new("type")
                        .long("type")
                        .value_name("type")
                        .required(true)
                        .help("single|nox|tiktok"),
                )
                .arg(
                    Arg::new("bg")
                        .long("bg")
                        .value_name("image")
                        .required(true)
                        .help("image to rotate (single), or background/reference image (nox/tiktok)"),
                )
                .arg(
                    Arg::new("thumb")
                        .long("thumb")
                        .value_name("image")
                        .help("foreground/rotated image (required for nox/tiktok)"),
                ),
        )
        .subcommand(
            Command::new("slide")
                .about("Slider captcha solver")
                .arg(
                    Arg::new("type")
                        .long("type")
                        .value_name("type")
                        .required(true)
                        .help("match|compare"),
                )
                .arg(
                    Arg::new("bg")
                        .long("bg")
                        .value_name("image")
                        .required(true)
                        .help("background image (path|URL|base64)"),
                )
                .arg(
                    Arg::new("thumb")
                        .long("thumb")
                        .value_name("image")
                        .required(true)
                        .help("slider/thumb image (path|URL|base64)"),
                ),
        )
}

fn get_string(m: &clap::ArgMatches, key: &str) -> String {
    m.get_one::<String>(key).cloned().unwrap_or_default()
}

/// CLI 入口；参数来自 `captcha-bypass cli ...`。
pub fn main(args: Vec<String>) {
    let matches = Command::new("cli")
        .about("Captcha bypass CLI")
        .subcommand_required(true)
        .arg_required_else_help(true)
        .subcommand(build_captcha())
        .subcommand(Command::new("health").about("Show service health information"))
        .try_get_matches_from(args);

    let matches = match matches {
        Ok(m) => m,
        Err(err) => {
            let _ = err.print();
            return;
        }
    };

    match matches.subcommand() {
        Some(("health", _)) => {
            run("health", || Ok::<_, anyhow::Error>(get_health()));
        }
        Some(("captcha", sub)) => match sub.subcommand() {
            Some(("detect", m)) => {
                let type_ = get_string(m, "type");
                let bg = get_string(m, "bg");
                let thumb = m.get_one::<String>("thumb").cloned();
                run("detect", || {
                    solve_detection(&DetectInput {
                        kind: type_,
                        bg,
                        thumb,
                    })
                });
            }
            Some(("ocr", m)) => {
                let type_ = get_string(m, "type");
                let bg = get_string(m, "bg");
                let action = get_string(m, "action");
                let range = m.get_one::<String>("range").cloned();
                run("ocr", || {
                    solve_ocr(&OcrInput {
                        kind: type_,
                        action,
                        bg,
                        range,
                    })
                });
            }
            Some(("rotate", m)) => {
                let type_ = get_string(m, "type");
                let bg = get_string(m, "bg");
                let thumb = m.get_one::<String>("thumb").cloned();
                run("rotate", || {
                    solve_rotate(&RotateInput {
                        kind: type_,
                        bg,
                        thumb,
                    })
                });
            }
            Some(("slide", m)) => {
                let type_ = get_string(m, "type");
                let bg = get_string(m, "bg");
                let thumb = get_string(m, "thumb");
                run("slide", || {
                    solve_slide(&SlideInput {
                        kind: type_,
                        bg,
                        thumb,
                    })
                });
            }
            _ => {}
        },
        _ => {}
    }
}
