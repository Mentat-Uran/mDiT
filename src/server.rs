use crate::recipes::{is_cancelled_err, GenerateContext, LoadedRecipe, RecipeRegistry};
use crate::request::{scan_models_dir, LoadRecipeRequest, MditRequestFile};

use anyhow::{bail, Result};
use axum::body::Bytes;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Path as AxumPath, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use chrono::Local;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::codecs::webp::WebPEncoder;
use image::{ExtendedColorType, ImageEncoder};
use percent_encoding::{utf8_percent_encode, AsciiSet, NON_ALPHANUMERIC};
use rand::RngCore;
use rust_embed::RustEmbed;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex as StdMutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{broadcast, mpsc, Mutex as AsyncMutex, Notify};
use tower_http::cors::{Any, CorsLayer};

#[derive(RustEmbed)]
#[folder = "web/dist"]
struct WebAssets;

const SUPPORTED_EXTS: &[(&str, &str)] = &[
    ("png", "image/png"),
    ("jpg", "image/jpeg"),
    ("jpeg", "image/jpeg"),
    ("webp", "image/webp"),
];

const PATH_SEGMENT_SET: &AsciiSet = &NON_ALPHANUMERIC.remove(b'-').remove(b'_').remove(b'.');

fn mime_for_image_ext(ext: &str) -> Option<&'static str> {
    let lower = ext.to_ascii_lowercase();
    SUPPORTED_EXTS
        .iter()
        .find(|(e, _)| *e == lower)
        .map(|(_, m)| *m)
}

fn encode_url_segment(name: &str) -> String {
    utf8_percent_encode(name, PATH_SEGMENT_SET).to_string()
}

fn safe_output_path(output_dir: &Path, filename: &str) -> std::result::Result<PathBuf, String> {
    if filename.is_empty()
        || filename.contains('/')
        || filename.contains('\\')
        || filename.contains("..")
        || filename.starts_with('.')
        || filename.contains('\0')
    {
        return Err("Invalid filename.".to_string());
    }
    let root = output_dir
        .canonicalize()
        .unwrap_or_else(|_| output_dir.to_path_buf());
    let dest = root.join(filename);
    if dest.parent() != Some(root.as_path()) {
        return Err("Resolved path escapes output directory.".to_string());
    }
    Ok(dest)
}

fn meta_path_for(img_path: &Path) -> PathBuf {
    let mut name = img_path.file_name().unwrap_or_default().to_os_string();
    name.push(".meta.json");
    img_path.with_file_name(name)
}

fn file_basename(p: &Path) -> String {
    p.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| p.display().to_string())
}

pub fn encode_image_bytes(
    rgb_u8: &[u8],
    width: u32,
    height: u32,
    format: &str,
    png_compress: u8,
    jpeg_quality: u8,
    metadata: Option<&Value>,
) -> Result<(Vec<u8>, &'static str)> {
    let mut buf = Vec::with_capacity((width as usize) * (height as usize) / 2);
    let mime = match format {
        "png" => {
            let comp = match png_compress {
                0 | 1 | 2 => CompressionType::Fast,
                7..=9 => CompressionType::Best,
                _ => CompressionType::Default,
            };
            let enc = PngEncoder::new_with_quality(&mut buf, comp, FilterType::Adaptive);
            enc.write_image(rgb_u8, width, height, ExtendedColorType::Rgb8)?;
            "image/png"
        }
        "jpeg" | "jpg" => {
            let enc = JpegEncoder::new_with_quality(&mut buf, jpeg_quality.clamp(1, 100));
            enc.write_image(rgb_u8, width, height, ExtendedColorType::Rgb8)?;
            "image/jpeg"
        }
        "webp" => {
            let enc = WebPEncoder::new_lossless(&mut buf);
            enc.write_image(rgb_u8, width, height, ExtendedColorType::Rgb8)?;
            "image/webp"
        }
        other => bail!("Unsupported image format: {other}"),
    };
    if let Some(meta) = metadata {
        buf = crate::image_meta::embed_metadata(buf, format, meta)?;
    }
    Ok((buf, mime))
}

#[derive(Debug, Deserialize)]
pub struct GenerateApiBody {
    pub recipe: String,
    /// Opaque recipe-specific request parameters validated and consumed by the bound recipe.
    pub params: Value,
    #[serde(default = "default_true")]
    pub return_base64: bool,
    #[serde(default)]
    pub save_name: Option<String>,
}

fn default_true() -> bool {
    true
}

fn format_err_chain(err: &anyhow::Error) -> String {
    format!("{err:#}")
}

impl GenerateApiBody {
    fn validate_envelope(&self) -> std::result::Result<(), String> {
        if self.recipe.trim().is_empty() {
            return Err("'recipe' must be a non-empty string.".to_string());
        }
        if !self.params.is_object() {
            return Err("'params' must be a JSON object.".to_string());
        }
        if let Some(ref name) = self.save_name {
            if name.contains('/') || name.contains('\\') || name.contains("..") {
                return Err(
                    "'save_name' must be a plain filename without path separators.".to_string(),
                );
            }
        }
        Ok(())
    }
}

#[derive(Clone)]
struct LoadedSnapshot {
    recipe_id: String,
    residency: String,
    startup_load_ms: f64,
    models: Value,
    pipeline: Value,
}

struct JobEntry {
    cancel: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

pub struct ServerState {
    pub registry: Arc<RecipeRegistry>,
    pub device_id: i32,
    pub models_dir: PathBuf,
    pub output_dir: Option<PathBuf>,
    gpu_slot: AsyncMutex<Option<Arc<dyn LoadedRecipe>>>,
    snapshot: RwLock<Option<LoadedSnapshot>>,
    loading_recipe: RwLock<Option<String>>,
    jobs: StdMutex<HashMap<String, JobEntry>>,
    ws_broadcast: broadcast::Sender<String>,
    shutdown_notify: Notify,
    shutting_down: AtomicBool,
}

impl ServerState {
    pub fn new(
        registry: RecipeRegistry,
        device_id: i32,
        models_dir: PathBuf,
        output_dir: Option<PathBuf>,
    ) -> Result<Self> {
        let output_dir = match output_dir {
            Some(d) => {
                fs::create_dir_all(&d)?;
                Some(d.canonicalize().unwrap_or(d))
            }
            None => None,
        };
        let models_dir = models_dir.canonicalize().unwrap_or(models_dir);
        let (ws_broadcast, _) = broadcast::channel(64);
        Ok(Self {
            registry: Arc::new(registry),
            device_id,
            models_dir,
            output_dir,
            gpu_slot: AsyncMutex::new(None),
            snapshot: RwLock::new(None),
            loading_recipe: RwLock::new(None),
            jobs: StdMutex::new(HashMap::new()),
            ws_broadcast,
            shutdown_notify: Notify::new(),
            shutting_down: AtomicBool::new(false),
        })
    }

    fn broadcast_ws(&self, msg_type: &str, data: Value) {
        let payload = json!({ "type": msg_type, "data": data }).to_string();
        let _ = self.ws_broadcast.send(payload);
    }

    pub fn broadcast_server_info(&self) {
        self.broadcast_ws("server_info", self.info_json());
    }

    pub fn broadcast_outputs_changed(&self) {
        self.broadcast_ws("outputs_changed", self.outputs_json());
    }

    pub fn outputs_json(&self) -> Value {
        let out_dir = self.output_dir.as_ref().map(|d| d.display().to_string());
        json!({
            "output_dir": out_dir,
            "items": self.list_outputs(),
        })
    }

    fn register_job(&self, request_id: &str) -> (Arc<AtomicBool>, Arc<Notify>) {
        let cancel = Arc::new(AtomicBool::new(false));
        let notify = Arc::new(Notify::new());
        if let Ok(mut map) = self.jobs.lock() {
            map.insert(
                request_id.to_string(),
                JobEntry {
                    cancel: Arc::clone(&cancel),
                    notify: Arc::clone(&notify),
                },
            );
        }
        (cancel, notify)
    }

    fn unregister_job(&self, request_id: &str) {
        if let Ok(mut map) = self.jobs.lock() {
            map.remove(request_id);
        }
    }

    pub fn cancel_job(&self, request_id: &str) -> bool {
        if let Ok(map) = self.jobs.lock() {
            if let Some(entry) = map.get(request_id) {
                entry.cancel.store(true, Ordering::SeqCst);
                entry.notify.notify_waiters();
                return true;
            }
        }
        false
    }

    pub fn cancel_all(&self, reason: &str) -> usize {
        let mut count = 0;
        if let Ok(map) = self.jobs.lock() {
            for entry in map.values() {
                entry.cancel.store(true, Ordering::SeqCst);
                entry.notify.notify_waiters();
                count += 1;
            }
        }
        if count > 0 {
            println!("[mdit-server] cancelling {count} active/queued request(s): {reason}");
        }
        count
    }

    fn active_job_count(&self) -> usize {
        self.jobs.lock().map(|m| m.len()).unwrap_or(0)
    }

    pub async fn load_recipe(
        self: &Arc<Self>,
        req: LoadRecipeRequest,
        allow_absolute_paths: bool,
    ) -> Result<Value> {
        if self.shutting_down.load(Ordering::SeqCst) {
            bail!("Server is shutting down");
        }
        // Validate recipe exists in registry before interrupting active requests.
        let _ = self.registry.get(&req.recipe)?;

        // Interrupt all running / queued generation requests before acquiring GPU slot.
        let cancelled = self.cancel_all(&format!("switching/loading recipe '{}'", req.recipe));
        if cancelled > 0 {
            println!("[mdit-server] waiting for {cancelled} cancelled request(s) to unwind...");
        }

        if let Ok(mut lr) = self.loading_recipe.write() {
            *lr = Some(req.recipe.clone());
        }
        self.broadcast_server_info();
        struct LoadingGuard<'a> {
            state: &'a ServerState,
        }
        impl Drop for LoadingGuard<'_> {
            fn drop(&mut self) {
                if let Ok(mut lr) = self.state.loading_recipe.write() {
                    *lr = None;
                }
                self.state.broadcast_server_info();
            }
        }
        let _loading_guard = LoadingGuard { state: self };

        let mut slot = self.gpu_slot.lock().await;
        if self.shutting_down.load(Ordering::SeqCst) {
            bail!("Server is shutting down");
        }

        // Unload previous recipe first so VRAM is freed before loading the new weights.
        if slot.is_some() {
            println!("[mdit-server] unloading previous recipe to release VRAM...");
            *slot = None;
            if let Ok(mut snap) = self.snapshot.write() {
                *snap = None;
            }
        }

        println!(
            "[mdit-server] loading recipe={} residency={} on cuda:{}...",
            req.recipe, req.residency, self.device_id
        );

        let registry = Arc::clone(&self.registry);
        let device_id = self.device_id;
        let models_dir = self.models_dir.clone();
        let req_clone = req.clone();
        let loaded_box = tokio::task::spawn_blocking(move || {
            let desc = registry.get(&req_clone.recipe)?;
            desc.load(device_id, &models_dir, req_clone, allow_absolute_paths)
        })
        .await??;

        let loaded: Arc<dyn LoadedRecipe> = Arc::from(loaded_box);
        let snap = LoadedSnapshot {
            recipe_id: loaded.id().to_string(),
            residency: loaded.residency().to_string(),
            startup_load_ms: loaded.startup_load_ms(),
            models: loaded.models_json(),
            pipeline: loaded.pipeline_spec(self.output_dir.as_deref()),
        };

        println!(
            "[mdit-server] recipe '{}' ready in {:.2}s",
            snap.recipe_id,
            snap.startup_load_ms / 1000.0
        );

        *slot = Some(loaded);
        if let Ok(mut s) = self.snapshot.write() {
            *s = Some(snap);
        }
        drop(slot);
        drop(_loading_guard);

        Ok(self.info_json())
    }

    pub async fn unload_recipe(self: &Arc<Self>) -> Value {
        self.cancel_all("unloading recipe");
        let mut slot = self.gpu_slot.lock().await;
        if slot.is_some() {
            println!("[mdit-server] recipe unloaded; VRAM released");
        }
        *slot = None;
        if let Ok(mut s) = self.snapshot.write() {
            *s = None;
        }
        drop(slot);
        let info = self.info_json();
        self.broadcast_ws("server_info", info.clone());
        info
    }

    pub fn info_json(&self) -> Value {
        let active_requests = self.active_job_count();
        let loading = self.loading_recipe.read().ok().and_then(|g| g.clone());
        let snap = self.snapshot.read().ok().and_then(|g| g.clone());
        let descriptors = self.registry.descriptors(&self.models_dir);

        let recipes_json: Vec<Value> = descriptors
            .into_iter()
            .map(|d| {
                let is_active = snap.as_ref().map(|s| s.recipe_id == d.id).unwrap_or(false);
                let active_meta = if is_active { snap.as_ref() } else { None };
                json!({
                    "id": d.id,
                    "family": d.family,
                    "label": d.label,
                    "description": d.description,
                    "active": is_active,
                    "loaded": is_active,
                    "residency_options": d.residency_options,
                    "model_schema": d.model_schema,
                    "request_schema": d.request_schema,
                    "default_load": d.default_load,
                    "default_params": d.default_params,
                    "residency": active_meta.map(|m| m.residency.as_str()),
                    "startup_load_ms": active_meta.map(|m| (m.startup_load_ms * 100.0).round() / 100.0),
                    "active_models": active_meta.map(|m| &m.models),
                    "pipeline": active_meta.map(|m| &m.pipeline),
                })
            })
            .collect();

        json!({
            "status": "ok",
            "runtime": "rust+cxx",
            "device": self.device_id,
            "recipe": snap.as_ref().map(|s| s.recipe_id.as_str()),
            "residency": snap.as_ref().map(|s| s.residency.as_str()),
            "startup_load_ms": snap.as_ref().map(|s| (s.startup_load_ms * 100.0).round() / 100.0).unwrap_or(0.0),
            "loading_recipe": loading,
            "busy": active_requests > 0,
            "active_requests": active_requests,
            "models_dir": self.models_dir.display().to_string(),
            "output_dir": self.output_dir.as_ref().map(|d| d.display().to_string()),
            "active_models": snap.as_ref().map(|s| &s.models),
            "pipeline": snap.as_ref().map(|s| &s.pipeline),
            "available_recipes": recipes_json,
        })
    }

    pub fn list_outputs(&self) -> Vec<Value> {
        let Some(ref dir) = self.output_dir else {
            return Vec::new();
        };
        let Ok(read_dir) = fs::read_dir(dir) else {
            return Vec::new();
        };
        let mut entries: Vec<(u128, PathBuf, &'static str, u64)> = Vec::new();
        for entry in read_dir.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let Some(ext) = p.extension().and_then(|e| e.to_str()) else {
                continue;
            };
            let Some(mime) = mime_for_image_ext(ext) else {
                continue;
            };
            let Ok(meta) = p.metadata() else {
                continue;
            };
            let mtime_ms = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_millis())
                .unwrap_or(0);
            entries.push((mtime_ms, p, mime, meta.len()));
        }
        entries.sort_by(|a, b| b.0.cmp(&a.0));

        entries
            .into_iter()
            .map(|(mtime_ms, p, mime, size_bytes)| {
                let name = file_basename(&p);
                let dims = image::image_dimensions(&p).ok();
                let meta: Option<Value> = crate::image_meta::read_embedded_metadata(&p).or_else(|| {
                    fs::read_to_string(meta_path_for(&p))
                        .ok()
                        .and_then(|s| serde_json::from_str(&s).ok())
                });
                json!({
                    "filename": name,
                    "url": format!("/v1/outputs/{}", encode_url_segment(&name)),
                    "mime_type": mime,
                    "size_bytes": size_bytes,
                    "width": dims.map(|d| d.0),
                    "height": dims.map(|d| d.1),
                    "modified_ms": mtime_ms as u64,
                    "meta": meta,
                })
            })
            .collect()
    }

    pub fn read_output(
        &self,
        filename: &str,
    ) -> std::result::Result<(Vec<u8>, &'static str, String), (StatusCode, String)> {
        let Some(ref dir) = self.output_dir else {
            return Err((
                StatusCode::NOT_FOUND,
                "Output directory is not configured.".into(),
            ));
        };
        let dest = safe_output_path(dir, filename).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        let ext = dest
            .extension()
            .and_then(|e| e.to_str())
            .ok_or_else(|| (StatusCode::NOT_FOUND, format!("Output not found: {filename}")))?;
        let mime = mime_for_image_ext(ext)
            .ok_or_else(|| (StatusCode::NOT_FOUND, format!("Output not found: {filename}")))?;
        if !dest.is_file() {
            return Err((StatusCode::NOT_FOUND, format!("Output not found: {filename}")));
        }
        let bytes = fs::read(&dest)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        Ok((bytes, mime, file_basename(&dest)))
    }

    pub fn delete_output(
        &self,
        filename: &str,
    ) -> std::result::Result<Value, (StatusCode, String)> {
        let Some(ref dir) = self.output_dir else {
            return Err((
                StatusCode::NOT_FOUND,
                "Output directory is not configured.".into(),
            ));
        };
        let dest = safe_output_path(dir, filename).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        let ext = dest
            .extension()
            .and_then(|e| e.to_str())
            .ok_or_else(|| (StatusCode::NOT_FOUND, format!("Output not found: {filename}")))?;
        if mime_for_image_ext(ext).is_none() || !dest.is_file() {
            return Err((StatusCode::NOT_FOUND, format!("Output not found: {filename}")));
        }
        fs::remove_file(&dest)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        let mp = meta_path_for(&dest);
        if mp.is_file() {
            let _ = fs::remove_file(mp);
        }
        let res = json!({ "deleted": true, "filename": file_basename(&dest) });
        self.broadcast_outputs_changed();
        Ok(res)
    }

    async fn execute_generate(
        self: Arc<Self>,
        request_id: String,
        body: GenerateApiBody,
        cancel: Arc<AtomicBool>,
        notify: Arc<Notify>,
        emit: Arc<dyn Fn(&str, Value) + Send + Sync>,
    ) -> Result<Value> {
        emit(
            "accepted",
            json!({
                "request_id": request_id,
                "recipe": body.recipe,
            }),
        );

        if cancel.load(Ordering::SeqCst) || self.shutting_down.load(Ordering::SeqCst) {
            bail!("MDIT_CANCELLED: cancelled before queueing");
        }

        // Fast check whether GPU is currently busy so we can emit `queued`.
        let slot_guard = match self.gpu_slot.try_lock() {
            Ok(g) => g,
            Err(_) => {
                emit("queued", json!({ "request_id": request_id }));
                tokio::select! {
                    biased;
                    _ = notify.notified() => {
                        bail!("MDIT_CANCELLED: cancelled while queued");
                    }
                    guard = self.gpu_slot.lock() => guard,
                }
            }
        };

        if cancel.load(Ordering::SeqCst) || self.shutting_down.load(Ordering::SeqCst) {
            bail!("MDIT_CANCELLED: cancelled before GPU execution");
        }

        let Some(loaded) = slot_guard.as_ref().map(Arc::clone) else {
            bail!("No recipe is currently loaded. Please load a recipe first.");
        };
        if loaded.id() != body.recipe {
            bail!(
                "Loaded recipe is '{}', but request requires '{}'. Switch recipe first.",
                loaded.id(),
                body.recipe
            );
        }

        loaded.validate_params(&body.params)?;

        let req_id_c = request_id.clone();
        let params_c = body.params.clone();
        let gen_ctx = GenerateContext {
            output_dir: self.output_dir.clone(),
            allow_local_image_paths: false,
        };
        let cancel_c = Arc::clone(&cancel);
        let emit_c = Arc::clone(&emit);
        let loaded_c = Arc::clone(&loaded);

        let gen_out = tokio::task::spawn_blocking(move || {
            loaded_c.generate(&req_id_c, &params_c, &gen_ctx, cancel_c, emit_c)
        })
        .await??;

        // Release GPU slot as soon as GPU inference finishes (before PNG disk I/O)!
        let models_cfg = loaded.models_json();
        let residency = loaded.residency().to_string();
        let recipe_id = loaded.id().to_string();
        drop(slot_guard);

        if cancel.load(Ordering::SeqCst) || self.shutting_down.load(Ordering::SeqCst) {
            bail!("MDIT_CANCELLED: cancelled before image encode");
        }

        emit(
            "progress",
            json!({
                "request_id": request_id,
                "stage": "image_encode",
                "step": 0,
                "total_steps": 1,
                "step_ms": 0.0,
                "progress": 0.99,
            }),
        );

        let created_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        let req_record = MditRequestFile {
            recipe: recipe_id.clone(),
            residency,
            models: models_cfg,
            params: gen_out.resolved_params.clone(),
        };
        let mut embed_meta = serde_json::to_value(&req_record)?;
        if let Some(obj) = embed_meta.as_object_mut() {
            obj.insert("timings".into(), gen_out.timings.clone());
            obj.insert("created_at_ms".into(), json!(created_ms));
        }

        let t_enc0 = Instant::now();
        let fmt = gen_out.image_format.clone();
        let png_comp = gen_out.png_compress;
        let jpg_q = gen_out.jpeg_quality;
        let width_u32 = gen_out.width as u32;
        let height_u32 = gen_out.height as u32;
        let rgb = gen_out.rgb_u8;
        let meta_for_encode = embed_meta.clone();
        let (img_bytes, mime_type) = tokio::task::spawn_blocking(move || {
            encode_image_bytes(
                &rgb,
                width_u32,
                height_u32,
                &fmt,
                png_comp,
                jpg_q,
                Some(&meta_for_encode),
            )
        })
        .await??;
        let encode_img_ms = t_enc0.elapsed().as_secs_f64() * 1000.0;

        let mut timings = gen_out.timings;
        if let Some(obj) = timings.as_object_mut() {
            obj.insert("image_encode_ms".into(), json!(encode_img_ms));
        }

        let mut saved_path: Option<String> = None;
        let mut saved_filename: Option<String> = None;

        if let (Some(ref save_name), Some(ref out_dir)) = (&body.save_name, &self.output_dir) {
            let candidate = if save_name.eq_ignore_ascii_case("auto") {
                let ext = if gen_out.image_format == "jpeg" {
                    "jpg"
                } else {
                    gen_out.image_format.as_str()
                };
                let ts = Local::now().format("%Y%m%d_%H%M%S");
                let short_id = &request_id[..request_id.len().min(4)];
                let prefix = recipe_id.replace('/', "_");
                format!("{prefix}_{ts}_s{}_{short_id}.{ext}", gen_out.seed)
            } else {
                save_name.clone()
            };

            let dest = safe_output_path(out_dir, &candidate).map_err(|e| anyhow::anyhow!(e))?;
            fs::write(&dest, &img_bytes)?;
            let fname = file_basename(&dest);

            // PNG & JPEG carry self-contained embedded metadata; keep sidecar only for WebP.
            if gen_out.image_format == "webp" {
                if let Some(obj) = embed_meta.as_object_mut() {
                    obj.insert("timings".into(), timings.clone());
                }
                fs::write(
                    meta_path_for(&dest),
                    serde_json::to_string_pretty(&embed_meta)?,
                )?;
            }

            saved_path = Some(dest.display().to_string());
            saved_filename = Some(fname);
            self.broadcast_outputs_changed();
        }

        let mut result = serde_json::Map::new();
        result.insert("request_id".into(), json!(request_id));
        result.insert("recipe".into(), json!(recipe_id));
        result.insert("width".into(), json!(gen_out.width));
        result.insert("height".into(), json!(gen_out.height));
        result.insert("seed".into(), json!(gen_out.seed));
        result.insert("mime_type".into(), json!(mime_type));
        result.insert("image_bytes".into(), json!(img_bytes.len()));
        result.insert("timings".into(), timings);
        if let (Some(sp), Some(sf)) = (saved_path, saved_filename) {
            result.insert("saved_path".into(), json!(sp));
            result.insert("filename".into(), json!(sf));
            result.insert(
                "url".into(),
                json!(format!("/v1/outputs/{}", encode_url_segment(&sf))),
            );
        }
        if body.return_base64 {
            let b64 = base64::engine::general_purpose::STANDARD.encode(&img_bytes);
            result.insert("image_base64".into(), json!(b64));
        }
        Ok(Value::Object(result))
    }
}

/// Automatically cancels any in-flight GPU requests initiated on a WebSocket
/// connection when that connection closes or drops before completion.
struct ConnJobsGuard {
    state: Arc<ServerState>,
    jobs: Arc<StdMutex<HashSet<String>>>,
}

impl Drop for ConnJobsGuard {
    fn drop(&mut self) {
        let ids: Vec<String> = self
            .jobs
            .lock()
            .map(|mut set| set.drain().collect())
            .unwrap_or_default();
        for id in ids {
            self.state.cancel_job(&id);
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WsClientMessage {
    Ping {
        #[serde(default)]
        ts: Option<u64>,
    },
    GetState {
        #[serde(default)]
        id: Option<String>,
    },
    ScanModels {
        #[serde(default)]
        id: Option<String>,
    },
    ListOutputs {
        #[serde(default)]
        id: Option<String>,
    },
    DeleteOutput {
        #[serde(default)]
        id: Option<String>,
        filename: String,
    },
    LoadRecipe {
        #[serde(default)]
        id: Option<String>,
        payload: LoadRecipeRequest,
    },
    UnloadRecipe {
        #[serde(default)]
        id: Option<String>,
    },
    Generate {
        #[serde(default)]
        id: Option<String>,
        recipe: String,
        params: Value,
        #[serde(default)]
        save_name: Option<String>,
        #[serde(default)]
        return_base64: bool,
    },
    Cancel {
        #[serde(default)]
        id: Option<String>,
        request_id: String,
    },
    CancelAll {
        #[serde(default)]
        id: Option<String>,
    },
}

fn ws_response_ok(id: Option<String>, data: Value) -> String {
    json!({
        "type": "response",
        "id": id,
        "ok": true,
        "data": data,
    })
    .to_string()
}

fn ws_response_err(id: Option<String>, error: impl Into<String>) -> String {
    json!({
        "type": "response",
        "id": id,
        "ok": false,
        "error": error.into(),
    })
    .to_string()
}

fn ws_generate_event(id: Option<&str>, event: &str, data: Value) -> String {
    json!({
        "type": "generate_event",
        "id": id,
        "event": event,
        "data": data,
    })
    .to_string()
}

async fn handle_ws(
    State(st): State<Arc<ServerState>>,
    ws: WebSocketUpgrade,
) -> Response {
    ws.max_message_size(64 * 1024 * 1024)
        .max_frame_size(64 * 1024 * 1024)
        .on_upgrade(move |socket| handle_ws_connection(socket, st))
}

async fn handle_ws_connection(mut socket: WebSocket, st: Arc<ServerState>) {
    let conn_jobs = Arc::new(StdMutex::new(HashSet::<String>::new()));
    let _jobs_guard = ConnJobsGuard {
        state: Arc::clone(&st),
        jobs: Arc::clone(&conn_jobs),
    };

    let (tx, mut rx) = mpsc::unbounded_channel::<String>();
    let mut bcast_rx = st.ws_broadcast.subscribe();
    let mut ping_interval = tokio::time::interval(Duration::from_secs(20));
    ping_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    // Skip immediate first tick.
    ping_interval.tick().await;

    // Push initial state snapshot immediately on connect.
    let initial = json!({ "type": "server_info", "data": st.info_json() }).to_string();
    if socket.send(Message::Text(initial.into())).await.is_err() {
        return;
    }

    loop {
        tokio::select! {
            _ = st.shutdown_notify.notified() => {
                let _ = socket.send(Message::Close(None)).await;
                break;
            }
            Some(out) = rx.recv() => {
                if socket.send(Message::Text(out.into())).await.is_err() {
                    break;
                }
            }
            bcast = bcast_rx.recv() => {
                match bcast {
                    Ok(msg) => {
                        if socket.send(Message::Text(msg.into())).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Lagged(_)) => {
                        let refresh = json!({ "type": "server_info", "data": st.info_json() }).to_string();
                        if socket.send(Message::Text(refresh.into())).await.is_err() {
                            break;
                        }
                    }
                    Err(broadcast::error::RecvError::Closed) => break,
                }
            }
            _ = ping_interval.tick() => {
                if socket.send(Message::Ping(Bytes::new())).await.is_err() {
                    break;
                }
            }
            incoming = socket.recv() => {
                let Some(frame) = incoming else {
                    break;
                };
                let msg = match frame {
                    Ok(m) => m,
                    Err(_) => break,
                };
                match msg {
                    Message::Text(text) => {
                        handle_ws_text_message(text.as_str(), &st, &tx, &conn_jobs);
                    }
                    Message::Ping(payload) => {
                        if socket.send(Message::Pong(payload)).await.is_err() {
                            break;
                        }
                    }
                    Message::Pong(_) | Message::Binary(_) => {}
                    Message::Close(_) => break,
                }
            }
        }
    }
}

fn handle_ws_text_message(
    raw: &str,
    st: &Arc<ServerState>,
    tx: &mpsc::UnboundedSender<String>,
    conn_jobs: &Arc<StdMutex<HashSet<String>>>,
) {
    let parsed: WsClientMessage = match serde_json::from_str(raw) {
        Ok(m) => m,
        Err(e) => {
            let _ = tx.send(ws_response_err(None, format!("Invalid WebSocket message: {e}")));
            return;
        }
    };

    match parsed {
        WsClientMessage::Ping { ts } => {
            let now_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            let _ = tx.send(
                json!({
                    "type": "pong",
                    "ts": ts,
                    "server_time_ms": now_ms,
                })
                .to_string(),
            );
        }
        WsClientMessage::GetState { id } => {
            let _ = tx.send(ws_response_ok(id, st.info_json()));
        }
        WsClientMessage::ScanModels { id } => {
            let st_c = Arc::clone(st);
            let tx_c = tx.clone();
            tokio::spawn(async move {
                let models_dir = st_c.models_dir.clone();
                let res = tokio::task::spawn_blocking(move || scan_models_dir(&models_dir)).await;
                match res {
                    Ok(scanned) => {
                        let val = serde_json::to_value(scanned).unwrap_or_else(|_| json!({}));
                        let _ = tx_c.send(ws_response_ok(id, val));
                    }
                    Err(e) => {
                        let _ = tx_c.send(ws_response_err(id, format!("Model scan failed: {e}")));
                    }
                }
            });
        }
        WsClientMessage::ListOutputs { id } => {
            let st_c = Arc::clone(st);
            let tx_c = tx.clone();
            tokio::spawn(async move {
                let res = tokio::task::spawn_blocking(move || st_c.outputs_json()).await;
                match res {
                    Ok(val) => {
                        let _ = tx_c.send(ws_response_ok(id, val));
                    }
                    Err(e) => {
                        let _ = tx_c.send(ws_response_err(id, format!("List outputs failed: {e}")));
                    }
                }
            });
        }
        WsClientMessage::DeleteOutput { id, filename } => match st.delete_output(&filename) {
            Ok(val) => {
                let _ = tx.send(ws_response_ok(id, val));
            }
            Err((_, msg)) => {
                let _ = tx.send(ws_response_err(id, msg));
            }
        },
        WsClientMessage::LoadRecipe { id, payload } => {
            let st_c = Arc::clone(st);
            let tx_c = tx.clone();
            tokio::spawn(async move {
                match st_c.load_recipe(payload, false).await {
                    Ok(info) => {
                        let _ = tx_c.send(ws_response_ok(id, info));
                    }
                    Err(e) => {
                        let _ = tx_c.send(ws_response_err(id, format_err_chain(&e)));
                    }
                }
            });
        }
        WsClientMessage::UnloadRecipe { id } => {
            let st_c = Arc::clone(st);
            let tx_c = tx.clone();
            tokio::spawn(async move {
                let info = st_c.unload_recipe().await;
                let _ = tx_c.send(ws_response_ok(id, info));
            });
        }
        WsClientMessage::Cancel { id, request_id } => {
            let found = st.cancel_job(&request_id);
            let _ = tx.send(ws_response_ok(
                id,
                json!({ "request_id": request_id, "cancelled": found }),
            ));
        }
        WsClientMessage::CancelAll { id } => {
            let count = st.cancel_all("WS cancel_all");
            let _ = tx.send(ws_response_ok(id, json!({ "cancelled_count": count })));
        }
        WsClientMessage::Generate {
            id,
            recipe,
            params,
            save_name,
            return_base64,
        } => {
            let body = GenerateApiBody {
                recipe,
                params,
                return_base64,
                save_name: save_name.or_else(|| Some("auto".to_string())),
            };
            if let Err(msg) = body.validate_envelope() {
                let _ = tx.send(ws_generate_event(
                    id.as_deref(),
                    "error",
                    json!({ "error": msg }),
                ));
                return;
            }
            if st.shutting_down.load(Ordering::SeqCst) {
                let _ = tx.send(ws_generate_event(
                    id.as_deref(),
                    "error",
                    json!({ "error": "Server is shutting down." }),
                ));
                return;
            }

            {
                let snap = st.snapshot.read().ok().and_then(|g| g.clone());
                match snap {
                    None => {
                        let _ = tx.send(ws_generate_event(
                            id.as_deref(),
                            "error",
                            json!({
                                "error": "No recipe is currently loaded. Select and load a recipe first."
                            }),
                        ));
                        return;
                    }
                    Some(ref s) if s.recipe_id != body.recipe => {
                        let _ = tx.send(ws_generate_event(
                            id.as_deref(),
                            "error",
                            json!({
                                "error": format!(
                                    "Loaded recipe '{}' does not match requested recipe '{}'. Switch recipe first.",
                                    s.recipe_id, body.recipe
                                )
                            }),
                        ));
                        return;
                    }
                    _ => {}
                }
            }

            let request_id = format!("{:012x}", rand::rng().next_u64() & 0xFFFF_FFFF_FFFF);
            let (cancel, notify) = st.register_job(&request_id);
            if let Ok(mut set) = conn_jobs.lock() {
                set.insert(request_id.clone());
            }

            let st_c = Arc::clone(st);
            let tx_c = tx.clone();
            let jobs_c = Arc::clone(conn_jobs);
            let req_id_c = request_id.clone();

            tokio::spawn(async move {
                let tx_ev = tx_c.clone();
                let id_ev = id.clone();
                let emit: Arc<dyn Fn(&str, Value) + Send + Sync> = Arc::new(move |ev_name, payload| {
                    let _ = tx_ev.send(ws_generate_event(id_ev.as_deref(), ev_name, payload));
                });

                let outcome = Arc::clone(&st_c)
                    .execute_generate(req_id_c.clone(), body, cancel, notify, emit)
                    .await;

                st_c.unregister_job(&req_id_c);
                if let Ok(mut set) = jobs_c.lock() {
                    set.remove(&req_id_c);
                }

                match outcome {
                    Ok(val) => {
                        let _ = tx_c.send(ws_generate_event(id.as_deref(), "result", val));
                    }
                    Err(e) if is_cancelled_err(&e) => {
                        let _ = tx_c.send(ws_generate_event(
                            id.as_deref(),
                            "cancelled",
                            json!({ "request_id": req_id_c, "reason": format_err_chain(&e) }),
                        ));
                    }
                    Err(e) => {
                        let _ = tx_c.send(ws_generate_event(
                            id.as_deref(),
                            "error",
                            json!({ "request_id": req_id_c, "error": format_err_chain(&e) }),
                        ));
                    }
                }
            });
        }
    }
}

#[derive(Serialize)]
struct ErrorBody {
    error: String,
}

fn json_error(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(ErrorBody { error: msg.into() })).into_response()
}

async fn handle_info(State(st): State<Arc<ServerState>>) -> Json<Value> {
    Json(st.info_json())
}

async fn handle_recipes(State(st): State<Arc<ServerState>>) -> Json<Value> {
    let info = st.info_json();
    Json(json!({
        "active": info["recipe"],
        "loading": info["loading_recipe"],
        "recipes": info["available_recipes"],
    }))
}

async fn handle_scan_models(State(st): State<Arc<ServerState>>) -> Json<Value> {
    let scanned = scan_models_dir(&st.models_dir);
    Json(serde_json::to_value(scanned).unwrap_or_else(|_| json!({})))
}

async fn handle_load_recipe(
    State(st): State<Arc<ServerState>>,
    body: std::result::Result<Json<LoadRecipeRequest>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(req) = match body {
        Ok(b) => b,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, e.body_text()),
    };
    match st.load_recipe(req, false).await {
        Ok(info) => (StatusCode::OK, Json(info)).into_response(),
        Err(e) => json_error(StatusCode::BAD_REQUEST, format_err_chain(&e)),
    }
}

async fn handle_unload_recipe(State(st): State<Arc<ServerState>>) -> Json<Value> {
    Json(st.unload_recipe().await)
}

async fn handle_cancel_job(
    State(st): State<Arc<ServerState>>,
    AxumPath(request_id): AxumPath<String>,
) -> Json<Value> {
    let found = st.cancel_job(&request_id);
    Json(json!({
        "request_id": request_id,
        "cancelled": found,
    }))
}

async fn handle_cancel_all(State(st): State<Arc<ServerState>>) -> Json<Value> {
    let count = st.cancel_all("API cancel_all");
    Json(json!({ "cancelled_count": count }))
}

async fn handle_list_outputs(State(st): State<Arc<ServerState>>) -> Json<Value> {
    Json(st.outputs_json())
}

async fn handle_get_output(
    State(st): State<Arc<ServerState>>,
    AxumPath(filename): AxumPath<String>,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    match st.read_output(&filename) {
        Ok((bytes, mime, safe_name)) => {
            let mut headers = HeaderMap::new();
            headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(mime));
            headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
            if query.get("download").map(|v| v.as_str()) == Some("1") {
                if let Ok(val) =
                    HeaderValue::from_str(&format!("attachment; filename=\"{safe_name}\""))
                {
                    headers.insert(header::CONTENT_DISPOSITION, val);
                }
            }
            (StatusCode::OK, headers, bytes).into_response()
        }
        Err((status, msg)) => json_error(status, msg),
    }
}

async fn handle_delete_output(
    State(st): State<Arc<ServerState>>,
    AxumPath(filename): AxumPath<String>,
) -> Response {
    match st.delete_output(&filename) {
        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
        Err((status, msg)) => json_error(status, msg),
    }
}

async fn handle_generate(
    State(st): State<Arc<ServerState>>,
    body: std::result::Result<Json<GenerateApiBody>, axum::extract::rejection::JsonRejection>,
) -> Response {
    let Json(params) = match body {
        Ok(b) => b,
        Err(err) => return json_error(StatusCode::BAD_REQUEST, err.body_text()),
    };
    if let Err(msg) = params.validate_envelope() {
        return json_error(StatusCode::BAD_REQUEST, msg);
    }
    if st.shutting_down.load(Ordering::SeqCst) {
        return json_error(StatusCode::SERVICE_UNAVAILABLE, "Server is shutting down.");
    }

    // Fast pre-check that requested recipe matches loaded recipe.
    {
        let snap = st.snapshot.read().ok().and_then(|g| g.clone());
        match snap {
            None => {
                return json_error(
                    StatusCode::CONFLICT,
                    "No recipe is currently loaded. Select and load a recipe first.",
                );
            }
            Some(ref s) if s.recipe_id != params.recipe => {
                return json_error(
                    StatusCode::CONFLICT,
                    format!(
                        "Loaded recipe '{}' does not match requested recipe '{}'. Switch recipe first.",
                        s.recipe_id, params.recipe
                    ),
                );
            }
            _ => {}
        }
    }

    let request_id = format!("{:012x}", rand::rng().next_u64() & 0xFFFF_FFFF_FFFF);
    let (cancel, notify) = st.register_job(&request_id);
    let noop: Arc<dyn Fn(&str, Value) + Send + Sync> = Arc::new(|_, _| {});
    let res = Arc::clone(&st)
        .execute_generate(request_id.clone(), params, cancel, notify, noop)
        .await;
    st.unregister_job(&request_id);
    match res {
        Ok(val) => (StatusCode::OK, Json(val)).into_response(),
        Err(e) if is_cancelled_err(&e) => json_error(
            StatusCode::from_u16(499).unwrap_or(StatusCode::CONFLICT),
            format_err_chain(&e),
        ),
        Err(e) => json_error(StatusCode::INTERNAL_SERVER_ERROR, format_err_chain(&e)),
    }
}

fn static_content_type(path: &str) -> &'static str {
    let ext = Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        _ => mime_guess::from_path(path)
            .first_raw()
            .unwrap_or("application/octet-stream"),
    }
}

async fn serve_embedded_ui(uri: Uri) -> Response {
    let path = uri.path();
    if path.starts_with("/v1/") {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("Unknown API path: {path}") })),
        )
            .into_response();
    }

    let rel = path.trim_start_matches('/');
    let lookup = if rel.is_empty() { "index.html" } else { rel };

    let (asset_path, asset) = match WebAssets::get(lookup) {
        Some(file) => (lookup, file),
        None => {
            if !lookup.contains('.') {
                match WebAssets::get("index.html") {
                    Some(index) => ("index.html", index),
                    None => {
                        return (
                            StatusCode::NOT_FOUND,
                            Json(json!({ "error": "Embedded Web UI index.html missing" })),
                        )
                            .into_response();
                    }
                }
            } else {
                return (
                    StatusCode::NOT_FOUND,
                    Json(json!({ "error": format!("Static asset not found: {path}") })),
                )
                    .into_response();
            }
        }
    };

    let ctype = static_content_type(asset_path);
    let cache_ctrl = if asset_path.ends_with(".html") {
        "no-cache"
    } else {
        "public, max-age=31536000, immutable"
    };
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(ctype));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache_ctrl));
    (StatusCode::OK, headers, asset.data.into_owned()).into_response()
}

pub fn has_embedded_ui() -> bool {
    WebAssets::get("index.html").is_some()
}

pub fn build_router(state: Arc<ServerState>) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods([Method::GET, Method::POST, Method::DELETE, Method::OPTIONS])
        .allow_headers([header::CONTENT_TYPE, header::ACCEPT]);

    Router::new()
        .route("/health", get(handle_info))
        .route("/v1/ws", get(handle_ws))
        .route("/v1/recipe", get(handle_info))
        .route("/v1/models", get(handle_info))
        .route("/v1/models/scan", get(handle_scan_models))
        .route("/v1/recipes", get(handle_recipes))
        .route("/v1/recipes/load", post(handle_load_recipe))
        .route("/v1/recipes/unload", post(handle_unload_recipe))
        .route(
            "/v1/generate",
            post(handle_generate).layer(DefaultBodyLimit::max(64 * 1024 * 1024)),
        )
        .route("/v1/generate/{request_id}/cancel", post(handle_cancel_job))
        .route("/v1/cancel_all", post(handle_cancel_all))
        .route("/v1/outputs", get(handle_list_outputs))
        .route(
            "/v1/outputs/{filename}",
            get(handle_get_output).delete(handle_delete_output),
        )
        .fallback(serve_embedded_ui)
        .layer(cors)
        .with_state(state)
}

pub async fn run_server(
    state: Arc<ServerState>,
    host: &str,
    port: u16,
    open_browser: bool,
) -> Result<()> {
    let app = build_router(Arc::clone(&state));

    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;

    let display_host = if host == "0.0.0.0" || host == "::" {
        "127.0.0.1"
    } else {
        host
    };
    let base_url = format!("http://{display_host}:{port}");
    println!(
        "[mdit-server] listening on http://{addr} (registered recipes: {:?})",
        state.registry.ids()
    );
    if has_embedded_ui() {
        println!("[mdit-server] Web UI (embedded): {base_url}/");
        if open_browser {
            let _ = open::that(format!("{base_url}/"));
        }
    }

    let shutdown_state = Arc::clone(&state);
    let shutdown_signal = async move {
        #[cfg(windows)]
        {
            let mut ctrl_break = tokio::signal::windows::ctrl_break().ok();
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = async {
                    if let Some(ref mut sig) = ctrl_break {
                        sig.recv().await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                } => {}
            }
        }
        #[cfg(not(windows))]
        {
            let _ = tokio::signal::ctrl_c().await;
        }
        shutdown_state.shutting_down.store(true, Ordering::SeqCst);
        let n = shutdown_state.cancel_all("SIGINT (Ctrl+C)");
        shutdown_state.shutdown_notify.notify_waiters();
        println!(
            "\n[mdit-server] SIGINT received (cancelled {n} active request(s)); stopping server..."
        );
    };

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal)
        .await?;

    // Wait briefly for any cancelled GPU job to finish current CUDA step and release VRAM cleanly.
    let cleanup = async {
        let mut slot = state.gpu_slot.lock().await;
        *slot = None;
    };
    let _ = tokio::time::timeout(Duration::from_secs(15), cleanup).await;
    println!("[mdit-server] shutdown complete.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    fn make_test_state() -> (Arc<ServerState>, PathBuf) {
        let base = std::env::temp_dir().join(format!(
            "mdit_srv_test_{}_{}",
            std::process::id(),
            rand::rng().next_u64()
        ));
        let models = base.join("models");
        let output = base.join("output");
        fs::create_dir_all(models.join("diffusion_models")).unwrap();
        fs::create_dir_all(&output).unwrap();
        fs::write(models.join("diffusion_models").join("demo.safetensors"), b"x").unwrap();

        let state = Arc::new(
            ServerState::new(RecipeRegistry::with_compiled_recipes(), 0, models, Some(output))
                .unwrap(),
        );
        (state, base)
    }

    #[test]
    fn safe_output_path_blocks_traversal() {
        let dir = std::env::temp_dir();
        assert!(safe_output_path(&dir, "ok_image.png").is_ok());
        assert!(safe_output_path(&dir, "").is_err());
        assert!(safe_output_path(&dir, "../secret.txt").is_err());
        assert!(safe_output_path(&dir, "sub/a.png").is_err());
        assert!(safe_output_path(&dir, "sub\\a.png").is_err());
        assert!(safe_output_path(&dir, ".hidden.png").is_err());
    }

    #[tokio::test]
    async fn router_serves_ui_recipes_outputs_metadata_and_enforces_security() {
        let (state, tmp_root) = make_test_state();
        let app = build_router(Arc::clone(&state));

        // 1. Embedded UI root
        let resp = app
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(resp.headers()[header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .contains("text/html"));

        // 2. /v1/recipes lists registered schema before any recipe is loaded
        let resp = app
            .clone()
            .oneshot(Request::builder().uri("/v1/recipes").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let val: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(val["active"].is_null());
        assert!(!val["recipes"].as_array().unwrap().is_empty());

        // 3. /v1/models/scan discovers temp model
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models/scan")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let scan: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            scan["categories"]["diffusion_models"],
            json!(["diffusion_models/demo.safetensors"])
        );

        // 4. POST /v1/generate before loading returns 409 Conflict
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/generate")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"recipe": "krea2/t2i", "params": {"prompt": "hi"}}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::CONFLICT);

        // 5. Path traversal on /v1/outputs returns 400
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/outputs/..%2FCargo.toml")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        // 6. Write PNG with embedded metadata and verify /v1/outputs + ?download=1 + DELETE
        let rgb = vec![64u8; 16 * 16 * 3];
        let meta = json!({
            "recipe": "krea2/t2i",
            "params": { "prompt": "测试提示词", "seed": 7 }
        });
        let (png_bytes, _) = encode_image_bytes(&rgb, 16, 16, "png", 1, 95, Some(&meta)).unwrap();
        let out_file = state.output_dir.as_ref().unwrap().join("sample.png");
        fs::write(&out_file, &png_bytes).unwrap();

        let resp = app
            .clone()
            .oneshot(Request::builder().uri("/v1/outputs").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let outs: Value = serde_json::from_slice(&body).unwrap();
        let item = &outs["items"][0];
        assert_eq!(item["filename"], "sample.png");
        assert_eq!(item["width"], 16);
        assert_eq!(item["meta"]["params"]["prompt"], "测试提示词");

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/outputs/sample.png?download=1")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(resp.headers()[header::CONTENT_DISPOSITION]
            .to_str()
            .unwrap()
            .contains("attachment"));

        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(Method::DELETE)
                    .uri("/v1/outputs/sample.png")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(!out_file.exists());

        // 7. Cancel endpoints respond cleanly
        let resp = app
            .oneshot(
                Request::builder()
                    .method(Method::POST)
                    .uri("/v1/cancel_all")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let _ = fs::remove_dir_all(&tmp_root);
    }

    #[tokio::test]
    async fn ws_text_dispatch_handles_ping_state_scan_and_errors() {
        let (state, tmp_root) = make_test_state();
        let (tx, mut rx) = mpsc::unbounded_channel::<String>();
        let jobs = Arc::new(StdMutex::new(HashSet::<String>::new()));

        // 1. Ping -> Pong
        handle_ws_text_message(r#"{"type":"ping","ts":12345}"#, &state, &tx, &jobs);
        let pong: Value = serde_json::from_str(&rx.recv().await.unwrap()).unwrap();
        assert_eq!(pong["type"], "pong");
        assert_eq!(pong["ts"], 12345);
        assert!(pong["server_time_ms"].as_u64().unwrap() > 0);

        // 2. GetState -> response with available_recipes
        handle_ws_text_message(r#"{"type":"get_state","id":"req-1"}"#, &state, &tx, &jobs);
        let st_msg: Value = serde_json::from_str(&rx.recv().await.unwrap()).unwrap();
        assert_eq!(st_msg["type"], "response");
        assert_eq!(st_msg["id"], "req-1");
        assert_eq!(st_msg["ok"], true);
        assert!(!st_msg["data"]["available_recipes"].as_array().unwrap().is_empty());

        // 3. ScanModels -> async response with temp model
        handle_ws_text_message(r#"{"type":"scan_models","id":"req-2"}"#, &state, &tx, &jobs);
        let scan_msg: Value = serde_json::from_str(&rx.recv().await.unwrap()).unwrap();
        assert_eq!(scan_msg["id"], "req-2");
        assert_eq!(scan_msg["ok"], true);
        assert_eq!(
            scan_msg["data"]["categories"]["diffusion_models"],
            json!(["diffusion_models/demo.safetensors"])
        );

        // 4. Generate while unloaded -> generate_event error
        handle_ws_text_message(
            r#"{"type":"generate","id":"gen-1","recipe":"krea2/t2i","params":{"prompt":"hi"}}"#,
            &state,
            &tx,
            &jobs,
        );
        let gen_err: Value = serde_json::from_str(&rx.recv().await.unwrap()).unwrap();
        assert_eq!(gen_err["type"], "generate_event");
        assert_eq!(gen_err["id"], "gen-1");
        assert_eq!(gen_err["event"], "error");
        assert!(gen_err["data"]["error"]
            .as_str()
            .unwrap()
            .contains("No recipe is currently loaded"));

        // 5. Malformed message -> error response
        handle_ws_text_message("{not-json", &state, &tx, &jobs);
        let bad: Value = serde_json::from_str(&rx.recv().await.unwrap()).unwrap();
        assert_eq!(bad["type"], "response");
        assert_eq!(bad["ok"], false);

        let _ = fs::remove_dir_all(&tmp_root);
    }
}
