//! 统一响应结构（code / msg / data）。

use serde::Serialize;

pub const APP_NAME: &str = "captcha-bypass";
pub const APP_DESC: &str = "Captcha bypass service.";
pub const APP_VERSION: &str = "1.1.3";
pub const WEBSITE_URL: &str = "https://github.com/Hiram-Wong/captcha-bypass";

#[derive(Debug, Serialize)]
pub struct ApiResponse<T> {
    pub code: i32,
    pub msg: String,
    pub data: Option<T>,
}

pub fn success<T: Serialize>(data: T) -> ApiResponse<T> {
    ApiResponse {
        code: 0,
        msg: "success".to_string(),
        data: Some(data),
    }
}

pub fn fail<T: Serialize>(message: impl Into<String>) -> ApiResponse<T> {
    ApiResponse {
        code: -1,
        msg: message.into(),
        data: None,
    }
}

/// 健康检查信息。
#[derive(Debug, Serialize)]
pub struct HealthInfo {
    pub name: String,
    pub homepage: String,
    pub version: String,
    pub timestamp: u64,
}

pub fn get_health() -> HealthInfo {
    let timestamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);

    HealthInfo {
        name: APP_NAME.to_string(),
        homepage: WEBSITE_URL.to_string(),
        version: APP_VERSION.to_string(),
        timestamp,
    }
}
