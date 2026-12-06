//! 推理会话池 + CTC 解码 + 匈牙利匹配。

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use anyhow::{anyhow, Result};
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;

static ORT_ENV: OnceLock<Environment> = OnceLock::new();
static ORT_INIT_LOCK: Mutex<()> = Mutex::new(());

/// 进程级 ONNX Runtime 环境（懒初始化）。
pub fn ort_env() -> Result<&'static Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }

    let _guard = ORT_INIT_LOCK.lock().map_err(|_| anyhow!("ort init lock poisoned"))?;
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }

    let env = ort::init()
        .with_name("captcha-bypass")
        .build()
        .map_err(|err| anyhow!("failed to init onnxruntime: {err}"))?;

    Ok(ORT_ENV.get_or_init(|| env))
}

/// 单次推理输出。
pub struct OrtOutput {
    pub data: Vec<f32>,
    pub dims: Vec<i64>,
    pub inference_time_ms: f64,
}

/// 会话池：每个槽位独立 Session，避免 `run(&mut self)` 串行化。
pub struct SessionPool {
    sessions: Vec<Mutex<Session>>,
    cursor: AtomicUsize,
    pub input_name: String,
    pub output_name: String,
}

impl SessionPool {
    pub fn load(model: &Path, pool_size: usize, intra_threads: usize) -> Result<Self> {
        let env = ort_env()?;
        let mut sessions = Vec::with_capacity(pool_size.max(1));
        let mut input_name = String::new();
        let mut output_name = String::new();

        for _ in 0..pool_size.max(1) {
            let mut builder = Session::builder(env)
                .map_err(|err| anyhow!("failed to create session builder: {err}"))?
                .with_optimization_level(GraphOptimizationLevel::All)
                .map_err(|err| anyhow!("failed to set graph optimization: {err}"))?
                .with_inter_threads(1)
                .map_err(|err| anyhow!("failed to set inter threads: {err}"))?;
            let session = if intra_threads > 0 {
                builder
                    .with_intra_threads(intra_threads)
                    .map_err(|err| anyhow!("failed to set intra threads: {err}"))?
                    .commit_from_file(model)
            } else {
                builder.commit_from_file(model)
            }
            .map_err(|err| anyhow!("failed to load model {}: {err}", model.display()))?;

            if input_name.is_empty() {
                input_name = session
                    .inputs()
                    .first()
                    .map(|i| i.name().to_string())
                    .ok_or_else(|| anyhow!("ONNX model has no input"))?;
                output_name = session
                    .outputs()
                    .first()
                    .map(|o| o.name().to_string())
                    .ok_or_else(|| anyhow!("ONNX model has no output"))?;
            }

            sessions.push(Mutex::new(session));
        }

        Ok(Self {
            sessions,
            cursor: AtomicUsize::new(0),
            input_name,
            output_name,
        })
    }

    /// 以 `[1, C, H, W]` 形状执行推理。
    pub fn run_nchw(&self, data: Vec<f32>, c: usize, h: usize, w: usize) -> Result<OrtOutput> {
        let idx = self.cursor.fetch_add(1, Ordering::Relaxed) % self.sessions.len();
        let mut session = self
            .sessions[idx]
            .lock()
            .map_err(|_| anyhow!("ONNX session poisoned"))?;

        let shape = vec![1i64, c as i64, h as i64, w as i64];
        let tensor = Tensor::from_array((shape, data))
            .map_err(|err| anyhow!("failed to create input tensor: {err}"))?;

        let start = std::time::Instant::now();
        let outputs = session
            .run(ort::inputs![tensor])
            .map_err(|err| anyhow!("failed to run inference: {err}"))?;

        let value = outputs
            .get(self.output_name.as_str())
            .ok_or_else(|| anyhow!("ONNX model did not return a tensor output"))?;

        let (dims, slice) = value
            .try_extract_tensor::<f32>()
            .map_err(|err| anyhow!("failed to extract output tensor: {err}"))?;
        let dims: Vec<i64> = dims.to_vec();
        let data: Vec<f32> = slice.to_vec();
        let inference_time_ms = start.elapsed().as_secs_f64() * 1000.0;

        Ok(OrtOutput {
            data,
            dims,
            inference_time_ms,
        })
    }
}

/// CTC 贪心解码参数。
pub struct CtcOptions<'a> {
    pub blank_index: usize,
    pub merge_repeated: bool,
    pub allowed_indices: Option<&'a [usize]>,
    pub layout_tnc: bool,
}

impl<'a> Default for CtcOptions<'a> {
    fn default() -> Self {
        Self {
            blank_index: 0,
            merge_repeated: true,
            allowed_indices: None,
            layout_tnc: true,
        }
    }
}

/// CTC 贪心解码（对齐原实现，支持 TNC / NTC / TC）。
pub fn ctc_greedy_decode(out: &OrtOutput, vocab: &[String], opts: &CtcOptions) -> String {
    let dims = &out.dims;
    let values = &out.data;

    let is_batch = dims.len() == 3;
    let (batch_size, max_time, num_classes) = if !is_batch {
        (1usize, dims[0] as usize, dims[1] as usize)
    } else if opts.layout_tnc {
        (dims[1] as usize, dims[0] as usize, dims[2] as usize)
    } else {
        (dims[0] as usize, dims[1] as usize, dims[2] as usize)
    };

    let mut results: Vec<String> = Vec::with_capacity(batch_size);
    let mut vocab_overflow = false;

    for b in 0..batch_size {
        let mut decoded: Vec<&str> = Vec::new();
        let mut prev_id = opts.blank_index;

        for t in 0..max_time {
            let frame_offset = if !is_batch {
                t * num_classes
            } else if opts.layout_tnc {
                t * batch_size * num_classes + b * num_classes
            } else {
                b * max_time * num_classes + t * num_classes
            };

            let mut max_id = 0usize;
            let mut max_val = f32::NEG_INFINITY;

            if let Some(allowed) = opts.allowed_indices {
                if !allowed.is_empty() {
                    for &c in allowed {
                        if c >= num_classes {
                            continue;
                        }
                        let val = values[frame_offset + c];
                        if val > max_val {
                            max_val = val;
                            max_id = c;
                        }
                    }
                    if !allowed.contains(&opts.blank_index) {
                        let blank_val = values[frame_offset + opts.blank_index];
                        if blank_val > max_val {
                            max_id = opts.blank_index;
                        }
                    }
                } else {
                    for c in 0..num_classes {
                        let val = values[frame_offset + c];
                        if val > max_val {
                            max_val = val;
                            max_id = c;
                        }
                    }
                }
            } else {
                for c in 0..num_classes {
                    let val = values[frame_offset + c];
                    if val > max_val {
                        max_val = val;
                        max_id = c;
                    }
                }
            }

            if max_id != opts.blank_index && (!opts.merge_repeated || max_id != prev_id) {
                if max_id < vocab.len() {
                    decoded.push(vocab[max_id].as_str());
                } else if !vocab_overflow {
                    vocab_overflow = true;
                }
            }

            prev_id = max_id;
        }

        results.push(decoded.join(""));
    }

    results.first().cloned().unwrap_or_default()
}

/// 匈牙利算法结果。
pub struct HungarianResult {
    pub cost: f64,
    pub assignment: Vec<i64>,
}

/// 匈牙利算法（最小代价完美匹配），复刻原实现。
pub fn hungarian(cost_matrix: &[Vec<f64>]) -> HungarianResult {
    let rows = cost_matrix.len();
    if rows == 0 {
        return HungarianResult {
            cost: 0.0,
            assignment: Vec::new(),
        };
    }

    let cols = cost_matrix[0].len();
    let n = rows.max(cols);
    let inf = 1e18f64;

    let mut cost = vec![vec![inf; n]; n];
    for i in 0..rows {
        for j in 0..cols {
            cost[i][j] = cost_matrix[i][j];
        }
    }

    let mut u = vec![0f64; n + 1];
    let mut v = vec![0f64; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut minv = vec![inf; n + 1];
        let mut used = vec![false; n + 1];

        let mut j0 = 0usize;
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = inf;
            let mut j1 = 0usize;

            for j in 1..=n {
                if used[j] {
                    continue;
                }
                let cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                if cur < minv[j] {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if minv[j] < delta {
                    delta = minv[j];
                    j1 = j;
                }
            }

            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }

            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }

        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut assignment = vec![-1i64; rows];
    let mut total_cost = 0f64;
    for j in 1..=n {
        let i = p[j];
        if i == 0 {
            continue;
        }
        let row = i - 1;
        let col = j - 1;
        if row < rows && col < cols {
            assignment[row] = col as i64;
            total_cost += cost_matrix[row][col];
        }
    }

    HungarianResult {
        cost: total_cost,
        assignment,
    }
}
