pub mod detect;
pub mod ocr;
pub mod rotate;
pub mod slide;

use anyhow::Result;
use once_cell::sync::OnceCell;

use crate::config::{config, ort_intra_threads, pool_size, resolve_path};
use crate::ort::SessionPool;

/// 每个能力一个懒加载的会话池。
pub struct ModelSlot {
    cell: OnceCell<SessionPool>,
    path_key: &'static str,
}

impl ModelSlot {
    pub const fn new(path_key: &'static str) -> Self {
        Self {
            cell: OnceCell::new(),
            path_key,
        }
    }

    pub fn get(&'static self) -> Result<&'static SessionPool> {
        self.cell.get_or_try_init(|| {
            let conf = config();
            let path = match self.path_key {
                "detect" => &conf.detect.model_path,
                "ocr" => &conf.ocr.model_path,
                "rotate" => &conf.rotate.model_path,
                _ => &conf.detect.model_path,
            };
            let resolved = resolve_path(path);
            SessionPool::load(&resolved, pool_size(), ort_intra_threads())
        })
    }
}
