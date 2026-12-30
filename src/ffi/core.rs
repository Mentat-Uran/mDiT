use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub struct LlmTokenSink {
    cb: Box<dyn FnMut(i32) + Send>,
    cancel: Arc<AtomicBool>,
}

impl LlmTokenSink {
    pub fn new<F>(cancel: Arc<AtomicBool>, f: F) -> Self
    where
        F: FnMut(i32) + Send + 'static,
    {
        Self {
            cb: Box::new(f),
            cancel,
        }
    }

    pub fn emit(&mut self, token_id: i32) {
        (self.cb)(token_id);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }
}

fn emit_llm_token(sink: &mut LlmTokenSink, token_id: i32) {
    (sink.cb)(token_id);
}

fn is_llm_cancelled(sink: &LlmTokenSink) -> bool {
    sink.cancel.load(Ordering::SeqCst)
}

#[cxx::bridge(namespace = "mdit::ffi")]
pub mod ffi {
    pub struct Nvfp4QuantOut {
        pub packed: Vec<u8>,
        pub scales_e4m3: Vec<u8>,
        pub scale_2: f32,
        pub snr_db: f32,
        pub rel_l2_err: f32,
        pub max_abs_err: f32,
    }

    pub struct GemmBenchOut {
        pub avg_ms: f32,
        pub tflops: f64,
    }

    pub struct LlmGenerateReqFfi {
        pub prompt_ids: Vec<i32>,
        pub max_new_tokens: i32,
        pub temperature: f32,
        pub top_p: f32,
        pub top_k: i32,
        pub repetition_penalty: f32,
        pub seed: u64,
        pub stop_token_ids: Vec<i32>,
    }

    pub struct LlmGenerateOutFfi {
        pub generated_ids: Vec<i32>,
        pub load_ms: f64,
        pub prefill_ms: f64,
        pub decode_ms: f64,
        pub cancelled: bool,
        pub stopped_by_eos: bool,
    }

    extern "Rust" {
        type LlmTokenSink;

        fn extend_bytes(dst: &mut Vec<u8>, src: &[u8]);
        fn emit_llm_token(sink: &mut LlmTokenSink, token_id: i32);
        fn is_llm_cancelled(sink: &LlmTokenSink) -> bool;
    }

    unsafe extern "C++" {
        include!("mdit/bridge_core.hpp");

        fn cuda_device_count() -> Result<i32>;
        fn query_device_arch(device_id: i32) -> Result<i32>;
        fn query_device_kernel_timeout(device_id: i32) -> Result<bool>;

        fn quantize_fp8_to_nvfp4(
            device_id: i32,
            fp8_bytes: &[u8],
            weight_scale: f32,
            rows: i32,
            cols: i32,
            comfy_blocked_scales: bool,
        ) -> Result<Nvfp4QuantOut>;

        fn quantize_bf16_to_nvfp4(
            device_id: i32,
            bf16_bytes: &[u8],
            rows: i32,
            cols: i32,
            comfy_blocked_scales: bool,
        ) -> Result<Nvfp4QuantOut>;

        fn bench_nvfp4_gemm(
            device_id: i32,
            rows: i32,
            in_features: i32,
            out_features: i32,
            mode: &str,
            warmup: i32,
            iters: i32,
        ) -> Result<GemmBenchOut>;

        /// Detect text-encoder LLM architecture from SafeTensors keys:
        /// returns "qwen3vl" or "qwen35".
        fn llm_detect_arch(model_path: &str) -> Result<String>;

        type LlmSessionHandle;

        /// Load a Qwen3-VL or Qwen3.5 checkpoint onto GPU once for repeated generation.
        fn create_llm_session(
            device_id: i32,
            model_path: &str,
        ) -> Result<UniquePtr<LlmSessionHandle>>;

        fn arch(self: &LlmSessionHandle) -> String;
        fn load_ms(self: &LlmSessionHandle) -> f64;

        fn generate(
            self: Pin<&mut LlmSessionHandle>,
            req: &LlmGenerateReqFfi,
            sink: &mut LlmTokenSink,
        ) -> Result<LlmGenerateOutFfi>;
    }
}

/// Safe Send wrapper around the opaque C++ LlmSessionHandle.
pub struct SendLlmSessionHandle(pub cxx::UniquePtr<ffi::LlmSessionHandle>);
unsafe impl Send for SendLlmSessionHandle {}

fn extend_bytes(dst: &mut Vec<u8>, src: &[u8]) {
    dst.extend_from_slice(src);
}
