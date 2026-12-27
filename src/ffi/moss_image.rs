use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct ProgressEvent {
    pub stage: String,
    pub step: i32,
    pub total_steps: i32,
    pub step_ms: f64,
    pub elapsed_ms: f64,
    pub progress: f64,
    pub image_index: i32,
    pub batch_size: i32,
}

pub struct ProgressSink {
    cb: Box<dyn FnMut(ProgressEvent) + Send>,
    cancel: Arc<AtomicBool>,
    images: Vec<(i32, u64, Vec<u8>)>,
}

impl ProgressSink {
    pub fn new<F>(cancel: Arc<AtomicBool>, f: F) -> Self
    where
        F: FnMut(ProgressEvent) + Send + 'static,
    {
        Self {
            cb: Box::new(f),
            cancel,
            images: Vec::new(),
        }
    }

    pub fn take_images(&mut self) -> Vec<(i32, u64, Vec<u8>)> {
        std::mem::take(&mut self.images)
    }
}

fn emit_progress(
    sink: &mut ProgressSink,
    stage: &str,
    step: i32,
    total_steps: i32,
    step_ms: f64,
    elapsed_ms: f64,
    progress: f64,
    image_index: i32,
    batch_size: i32,
) {
    (sink.cb)(ProgressEvent {
        stage: stage.to_string(),
        step,
        total_steps,
        step_ms,
        elapsed_ms,
        progress,
        image_index,
        batch_size,
    });
}

fn emit_image(sink: &mut ProgressSink, image_index: i32, seed: u64, rgb_u8: &[u8]) {
    sink.images.push((image_index, seed, rgb_u8.to_vec()));
}

fn is_cancelled(sink: &ProgressSink) -> bool {
    sink.cancel.load(Ordering::SeqCst)
}

pub struct LlmSink(pub crate::ffi::core::LlmTokenSink);

fn emit_llm_token(sink: &mut LlmSink, token_id: i32) {
    sink.0.emit(token_id);
}

fn is_llm_cancelled(sink: &LlmSink) -> bool {
    sink.0.is_cancelled()
}

fn extend_bytes(dst: &mut Vec<u8>, src: &[u8]) {
    dst.extend_from_slice(src);
}

#[cxx::bridge(namespace = "mdit::ffi::moss_image")]
pub mod ffi {
    #[derive(Clone, Debug)]
    pub struct LoraSpecFfi {
        pub path: String,
        pub strength: f32,
    }

    #[derive(Clone, Debug, Default)]
    pub struct ImageInputFfi {
        pub width: i32,
        pub height: i32,
        pub rgb_u8: Vec<u8>,
    }

    pub struct T2IRequestFfi {
        pub pos_token_ids: Vec<i32>,
        pub neg_token_ids: Vec<i32>,
        pub width: i32,
        pub height: i32,
        pub steps: i32,
        pub cfg_scale: f32,
        pub shift: f32,
        pub sampler: i32,
        pub slg_layer: i32,
        pub slg_start_percent: f32,
        pub slg_end_percent: f32,
        pub seed: u64,
        pub seeds: Vec<u64>,
        pub vae_tile_size: i32,
        pub vae_tile_overlap: i32,
        pub use_cuda_graph: bool,
    }

    #[derive(Clone, Debug, Default)]
    pub struct T2ITimingsFfi {
        pub load_text_ms: f64,
        pub encode_text_ms: f64,
        pub load_dit_ms: f64,
        pub prepare_cond_ms: f64,
        pub graph_capture_ms: f64,
        pub denoise_ms: f64,
        pub load_vae_ms: f64,
        pub vae_decode_ms: f64,
        pub total_ms: f64,
    }

    pub struct T2IResultFfi {
        pub width: i32,
        pub height: i32,
        pub rgb_u8: Vec<u8>,
        pub timings: T2ITimingsFfi,
    }

    pub struct I2IRequestFfi {
        pub pos_token_ids: Vec<i32>,
        pub neg_token_ids: Vec<i32>,
        pub mode: i32,
        pub ref_images: Vec<ImageInputFfi>,
        pub init_image: ImageInputFfi,
        pub reuse_first_ref_as_init: bool,
        pub width: i32,
        pub height: i32,
        pub steps: i32,
        pub denoise: f32,
        pub cfg_scale: f32,
        pub shift: f32,
        pub sampler: i32,
        pub scheduler: i32,
        pub slg_layer: i32,
        pub slg_start_percent: f32,
        pub slg_end_percent: f32,
        pub seed: u64,
        pub seeds: Vec<u64>,
        pub vae_tile_size: i32,
        pub vae_tile_overlap: i32,
        pub use_cuda_graph: bool,
    }

    #[derive(Clone, Debug, Default)]
    pub struct I2ITimingsFfi {
        pub load_vae_ms: f64,
        pub vae_encode_ms: f64,
        pub load_text_ms: f64,
        pub encode_text_ms: f64,
        pub load_dit_ms: f64,
        pub prepare_cond_ms: f64,
        pub preprocess_refs_ms: f64,
        pub graph_capture_ms: f64,
        pub denoise_ms: f64,
        pub vae_decode_ms: f64,
        pub total_ms: f64,
    }

    pub struct I2IResultFfi {
        pub width: i32,
        pub height: i32,
        pub rgb_u8: Vec<u8>,
        pub timings: I2ITimingsFfi,
    }

    extern "Rust" {
        type ProgressSink;
        type LlmSink;

        fn emit_progress(
            sink: &mut ProgressSink,
            stage: &str,
            step: i32,
            total_steps: i32,
            step_ms: f64,
            elapsed_ms: f64,
            progress: f64,
            image_index: i32,
            batch_size: i32,
        );

        fn emit_image(sink: &mut ProgressSink, image_index: i32, seed: u64, rgb_u8: &[u8]);

        fn is_cancelled(sink: &ProgressSink) -> bool;

        fn emit_llm_token(sink: &mut LlmSink, token_id: i32);
        fn is_llm_cancelled(sink: &LlmSink) -> bool;

        fn extend_bytes(dst: &mut Vec<u8>, src: &[u8]);
    }

    unsafe extern "C++" {
        include!("mdit/bridge_core.hpp");
        include!("mdit-recipes/moss_image/bridge.hpp");

        #[namespace = "mdit::ffi"]
        type LlmGenerateReqFfi = crate::ffi::core::ffi::LlmGenerateReqFfi;
        #[namespace = "mdit::ffi"]
        type LlmGenerateOutFfi = crate::ffi::core::ffi::LlmGenerateOutFfi;

        type MossImageT2IHandle;
        type MossImageI2IHandle;

        fn create_moss_image_t2i(
            device_id: i32,
            qwen35_path: &str,
            dit_path: &str,
            vae_path: &str,
            loras: &[LoraSpecFfi],
            residency: i32,
        ) -> Result<UniquePtr<MossImageT2IHandle>>;

        fn startup_load_ms(self: &MossImageT2IHandle) -> f64;

        fn generate(
            self: Pin<&mut MossImageT2IHandle>,
            req: &T2IRequestFfi,
            sink: &mut ProgressSink,
        ) -> Result<T2IResultFfi>;

        fn generate_text(
            self: Pin<&mut MossImageT2IHandle>,
            req: &LlmGenerateReqFfi,
            sink: &mut LlmSink,
        ) -> Result<LlmGenerateOutFfi>;

        fn create_moss_image_i2i(
            device_id: i32,
            qwen35_path: &str,
            dit_path: &str,
            vae_path: &str,
            loras: &[LoraSpecFfi],
            residency: i32,
        ) -> Result<UniquePtr<MossImageI2IHandle>>;

        fn startup_load_ms(self: &MossImageI2IHandle) -> f64;

        fn generate(
            self: Pin<&mut MossImageI2IHandle>,
            req: &I2IRequestFfi,
            sink: &mut ProgressSink,
        ) -> Result<I2IResultFfi>;

        fn generate_text(
            self: Pin<&mut MossImageI2IHandle>,
            req: &LlmGenerateReqFfi,
            sink: &mut LlmSink,
        ) -> Result<LlmGenerateOutFfi>;
    }
}

/// Safe Send wrapper around the opaque C++ MossImageT2IHandle.
pub struct SendMossImageHandle(pub cxx::UniquePtr<ffi::MossImageT2IHandle>);
unsafe impl Send for SendMossImageHandle {}

/// Safe Send wrapper around the opaque C++ MossImageI2IHandle.
pub struct SendMossImageI2IHandle(pub cxx::UniquePtr<ffi::MossImageI2IHandle>);
unsafe impl Send for SendMossImageI2IHandle {}
