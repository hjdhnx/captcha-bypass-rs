//! 轻量日志，格式对齐原实现：`HH:MM:SS.mmm [LEVEL] [CONTEXT] message`。

use std::sync::atomic::{AtomicU8, Ordering};

use crate::config::config;

const SILLY: u8 = 0;
const DEBUG: u8 = 1;
const INFO: u8 = 2;
const WARN: u8 = 3;
const ERROR: u8 = 4;

static LEVEL: AtomicU8 = AtomicU8::new(255);

fn level_weight(name: &str) -> Option<u8> {
    match name {
        "silly" => Some(SILLY),
        "debug" => Some(DEBUG),
        "info" => Some(INFO),
        "warn" => Some(WARN),
        "error" => Some(ERROR),
        _ => None,
    }
}

fn current() -> u8 {
    let v = LEVEL.load(Ordering::Relaxed);
    if v != 255 {
        return v;
    }
    let w = level_weight(&config().log_level).unwrap_or(255);
    LEVEL.store(w, Ordering::Relaxed);
    w
}

fn enabled(level: u8) -> bool {
    current() != 255 && level >= current()
}

fn timestamp() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let secs = now.as_secs();
    let millis = now.subsec_millis();
    // 本地时区（与 JS Date 行为一致）
    let offset = local_offset_secs();
    let total = secs as i64 + offset;
    let day = total.rem_euclid(86400);
    let h = day / 3600;
    let m = (day % 3600) / 60;
    let s = day % 60;
    format!("{h:02}:{m:02}:{s:02}.{millis:03}")
}

#[cfg(not(windows))]
fn local_offset_secs() -> i64 {
    // 通过 libc localtime_r 获取时区偏移，避免引入额外依赖。
    #[repr(C)]
    struct Tm {
        tm_sec: i32,
        tm_min: i32,
        tm_hour: i32,
        tm_mday: i32,
        tm_mon: i32,
        tm_year: i32,
        tm_wday: i32,
        tm_yday: i32,
        tm_isdst: i32,
        tm_gmtoff: i64,
        tm_zone: *const i8,
    }

    extern "C" {
        fn localtime_r(timep: *const i64, result: *mut Tm) -> *mut Tm;
    }

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let mut tm = Tm {
        tm_sec: 0,
        tm_min: 0,
        tm_hour: 0,
        tm_mday: 0,
        tm_mon: 0,
        tm_year: 0,
        tm_wday: 0,
        tm_yday: 0,
        tm_isdst: 0,
        tm_gmtoff: 0,
        tm_zone: std::ptr::null(),
    };
    unsafe {
        localtime_r(&now, &mut tm);
    }
    tm.tm_gmtoff
}

#[cfg(windows)]
fn local_offset_secs() -> i64 {
    // MSVC CRT 没有 localtime_r / tm_gmtoff：用 _localtime64_s 取本地时间字段，
    // 再用 _mkgmtime64 把这些字段按 UTC 还原为 time_t，二者之差即本地时区偏移
    // （自动包含夏令时），与 Unix 分支的 tm_gmtoff 语义一致。
    #[repr(C)]
    struct Tm {
        tm_sec: i32,
        tm_min: i32,
        tm_hour: i32,
        tm_mday: i32,
        tm_mon: i32,
        tm_year: i32,
        tm_wday: i32,
        tm_yday: i32,
        tm_isdst: i32,
    }

    extern "C" {
        fn _localtime64_s(result: *mut Tm, timep: *const i64) -> i32;
        fn _mkgmtime64(timeptr: *mut Tm) -> i64;
    }

    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let mut tm = Tm {
        tm_sec: 0,
        tm_min: 0,
        tm_hour: 0,
        tm_mday: 0,
        tm_mon: 0,
        tm_year: 0,
        tm_wday: 0,
        tm_yday: 0,
        tm_isdst: 0,
    };
    unsafe {
        if _localtime64_s(&mut tm, &now) != 0 {
            return 0;
        }
        _mkgmtime64(&mut tm) - now
    }
}

fn print(level: u8, level_name: &str, context: Option<&str>, msg: &str) {
    if !enabled(level) {
        return;
    }
    let mut line = format!("{} [{}]", timestamp(), level_name);
    if let Some(ctx) = context {
        line.push_str(&format!(" [{ctx}]"));
    }
    line.push(' ');
    line.push_str(msg);
    println!("{line}");
}

/// 带上下文的日志句柄。
#[derive(Clone, Copy)]
pub struct Log {
    context: Option<&'static str>,
}

impl Log {
    pub const fn new(context: &'static str) -> Self {
        Self {
            context: Some(context),
        }
    }

    pub const fn root() -> Self {
        Self { context: None }
    }

    pub fn debug(&self, msg: impl AsRef<str>) {
        print(DEBUG, "DEBUG", self.context, msg.as_ref());
    }

    pub fn silly(&self, msg: impl AsRef<str>) {
        print(SILLY, "SILLY", self.context, msg.as_ref());
    }

    pub fn info(&self, msg: impl AsRef<str>) {
        print(INFO, "INFO", self.context, msg.as_ref());
    }

    pub fn warn(&self, msg: impl AsRef<str>) {
        print(WARN, "WARN", self.context, msg.as_ref());
    }

    pub fn error(&self, msg: impl AsRef<str>) {
        print(ERROR, "ERROR", self.context, msg.as_ref());
    }
}
