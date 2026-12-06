//! 统一入口：`captcha-bypass server` / `captcha-bypass cli ...` / `captcha-bypass mcp`

use clap::{Arg, Command};

use captcha_core::response::{APP_DESC, APP_NAME, APP_VERSION};

fn main() {
    // 统一加载 .env（server / cli / mcp 三个子命令共用）
    let _ = dotenvy::dotenv();

    let matches = Command::new(APP_NAME)
        .version(APP_VERSION)
        .about(APP_DESC)
        .subcommand_required(true)
        .arg_required_else_help(true)
        .subcommand(Command::new("server").about("Captcha bypass Server"))
        .subcommand(
            Command::new("mcp")
                .about("MCP server over stdio (proxies to a running HTTP service)")
                .arg(
                    Arg::new("base-url")
                        .long("base-url")
                        .value_name("URL")
                        .help("HTTP service address (env BASE_URL, default 127.0.0.1:7788)"),
                )
                .arg(
                    Arg::new("token")
                        .long("token")
                        .value_name("TOKEN")
                        .help("Bearer token, one of the server AUTH_KEYS (env TOKEN)"),
                )
                .arg(
                    Arg::new("timeout")
                        .long("timeout")
                        .value_name("MS")
                        .value_parser(clap::value_parser!(u64))
                        .help("Per-request timeout in ms (env TIMEOUT, default 120000)"),
                ),
        )
        .subcommand(
            Command::new("cli")
                .about("Captcha bypass CLI")
                .disable_help_flag(true)
                .disable_version_flag(true)
                .allow_hyphen_values(true)
                .arg(
                    Arg::new("args")
                        .num_args(0..)
                        .allow_hyphen_values(true)
                        .trailing_var_arg(true),
                ),
        )
        .try_get_matches_from(std::env::args());

    let matches = match matches {
        Ok(m) => m,
        Err(err) => {
            let _ = err.print();
            return;
        }
    };

    match matches.subcommand() {
        Some(("server", _)) => {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("failed to build runtime");
            if let Err(err) = rt.block_on(captcha_server::start()) {
                eprintln!("执行失败: {err}");
                std::process::exit(1);
            }
        }
        Some(("mcp", sub)) => {
            let base_url = sub.get_one::<String>("base-url").cloned();
            let token = sub.get_one::<String>("token").cloned();
            let timeout = sub.get_one::<u64>("timeout").copied();
            if let Err(err) = captcha_mcp::run(base_url, token, timeout) {
                eprintln!("MCP 服务异常: {err}");
                std::process::exit(1);
            }
        }
        Some(("cli", sub)) => {
            let mut args: Vec<String> = vec!["cli".to_string()];
            if let Some(values) = sub.get_many::<String>("args") {
                args.extend(values.cloned());
            }
            captcha_cli::main(args);
        }
        _ => {}
    }
}
