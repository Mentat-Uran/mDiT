mod export;
mod ffi;
mod gallery_db;
mod image_input;
mod image_meta;
mod prompt_assist;
mod recipes;
mod request;
mod server;
mod tokenizer;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use rand::RngCore;
use recipes::{arch_precision_labels, is_cancelled_err, GenerateContext, RecipeRegistry};
use request::{default_models_dir, LoadRecipeRequest, MditRequestFile};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "mdit",
    version,
    about = "Single-binary static C++/CUDA + Rust inference engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// List statically registered recipes and GPU info
    Info {
        #[arg(long, default_value_t = 0)]
        device: i32,
    },
    /// Convert BF16/FP8 SafeTensors to ComfyUI NVFP4
    Export {
        src: PathBuf,
        dst: PathBuf,
        #[arg(long, default_value_t = 0)]
        device: i32,
        #[arg(long)]
        keep_vision: bool,
    },
    /// Run a one-shot inference request from a mdit Request JSON
    Generate {
        /// Path to mdit Request JSON (binds recipe, models, and recipe-specific params)
        #[arg(short = 'r', long)]
        request: PathBuf,
        /// Root models directory (default: ./models)
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Override residency policy (stage_partitioned / dit_resident / all_resident)
        #[arg(long)]
        residency: Option<String>,
        /// Override any parameter inside `params` as key=value (JSON value or string, repeatable)
        #[arg(long = "set")]
        set_params: Vec<String>,
        /// CUDA device ordinal
        #[arg(long, default_value_t = 0)]
        device: i32,
        /// Number of sequential batches to generate (1..=64)
        #[arg(long, default_value_t = 1)]
        batches: u32,
        /// Number of images generated in parallel per batch on GPU (1..=16)
        #[arg(long, default_value_t = 1)]
        batch_size: u32,
        #[arg(short = 'o', long, default_value = "output/out.png")]
        output: PathBuf,
    },
    /// Start HTTP/SSE server + embedded Web UI (select & load recipes dynamically in UI)
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Root models directory scanned by the UI for recipe loading
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Directory for saved images & gallery
        #[arg(long, default_value = "output")]
        output_dir: PathBuf,
        /// CUDA device ordinal
        #[arg(long, default_value_t = 0)]
        device: i32,
        /// Optional: pre-load recipe & models from a mdit Request JSON at startup
        #[arg(long)]
        preload_request: Option<PathBuf>,
        /// Override residency policy for --preload-request (stage_partitioned / dit_resident / all_resident)
        #[arg(long)]
        residency: Option<String>,
        /// Open the embedded Web UI in the default browser once listening
        #[arg(long)]
        open: bool,
    },
    /// Benchmark NVFP4 GEMM on reference shapes
    BenchGemm {
        #[arg(long, default_value_t = 0)]
        device: i32,
        /// GEMM mode: w4a4 (SM120) or w4a8 (SM86/SM89/SM120); defaults to best supported by device
        #[arg(long)]
        mode: Option<String>,
    },
}

fn cmd_info(device: i32) -> Result<()> {
    let reg = RecipeRegistry::with_compiled_recipes();
    let count = ffi::core::ffi::cuda_device_count()?;
    let arch = ffi::core::ffi::query_device_arch(device)?;
    let prec = arch_precision_labels(arch);
    println!("mdit single-binary runtime (Rust + cxx + static C++/CUDA)");
    println!("  CUDA devices:       {count} (cuda:{device} -> SM{arch})");
    println!(
        "  Precision policy:   NVFP4={} / {} | FP8 TE={} | Attn={}",
        prec.nvfp4_smooth, prec.nvfp4_sensitive, prec.fp8_te, prec.attention
    );
    println!("  Registered recipes: {:?}", reg.ids());
    println!("  Embedded Web UI:    {}", server::has_embedded_ui());
    Ok(())
}

fn cmd_export(src: PathBuf, dst: PathBuf, device: i32, keep_vision: bool) -> Result<()> {
    let stats = export::export_comfy_nvfp4(&src, &dst, device, keep_vision)?;
    println!(
        "Exported {} in {:.2}s: {:.2} GB -> {:.2} GB ({} NVFP4 layers, {} copied, SNR min={:.2} dB mean={:.2} dB, max_rel_l2={:.4})",
        stats.output.display(),
        stats.wall_seconds,
        stats.source_bytes as f64 / 1e9,
        stats.output_bytes as f64 / 1e9,
        stats.quantized_layers,
        stats.copied_tensors,
        stats.min_snr_db,
        stats.mean_snr_db,
        stats.max_rel_l2_err,
    );
    Ok(())
}

fn cmd_bench_gemm(device: i32, mode_opt: Option<&str>) -> Result<()> {
    let arch = ffi::core::ffi::query_device_arch(device)?;
    let mode = mode_opt.unwrap_or(if arch >= 120 { "w4a4" } else { "w4a8" });
    let shapes = [
        ("wq / gate / wo", 32700, 6144, 6144),
        ("wk / wv (4:1 GQA)", 32700, 6144, 1536),
        ("mlp gate_up (2-chunk)", 16350, 6144, 32768),
        ("mlp down (2-chunk)", 16350, 16384, 6144),
    ];
    println!("GPU SM{arch} NVFP4 GEMM benchmark (mode={mode}):");
    for (label, m, k, n) in shapes {
        let res = ffi::core::ffi::bench_nvfp4_gemm(device, m, k, n, mode, 3, 10)?;
        println!(
            "  {label:24} [{m:5} x {k:5} -> {n:5}]: {:7.3} ms  ({:6.1} TFLOPS)",
            res.avg_ms, res.tflops
        );
    }
    Ok(())
}

fn apply_param_overrides(params: &mut Value, overrides: &[String]) -> Result<()> {
    let Some(obj) = params.as_object_mut() else {
        bail!("Request 'params' must be a JSON object");
    };
    for spec in overrides {
        let Some((k, raw_v)) = spec.split_once('=') else {
            bail!("Invalid --set override '{spec}' (expected key=value)");
        };
        let parsed: Value = serde_json::from_str(raw_v).unwrap_or_else(|_| json!(raw_v));
        obj.insert(k.trim().to_string(), parsed);
    }
    Ok(())
}

fn indexed_output_path(base: &PathBuf, global_idx: usize, total_images: usize) -> PathBuf {
    if total_images <= 1 {
        return base.clone();
    }
    let stem = base
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("out");
    let filename = match base.extension().and_then(|e| e.to_str()) {
        Some(ext) if !ext.is_empty() => format!("{stem}_{global_idx:03}.{ext}"),
        _ => format!("{stem}_{global_idx:03}"),
    };
    match base.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(filename),
        _ => PathBuf::from(filename),
    }
}

fn explicit_seed_override(overrides: &[String]) -> Option<u64> {
    let mut found = None;
    for spec in overrides {
        if let Some((k, raw_v)) = spec.split_once('=') {
            if k.trim() == "seed" {
                if let Ok(v) = raw_v.trim().parse::<i64>() {
                    found = if v >= 0 { Some(v as u64) } else { None };
                }
            }
        }
    }
    found
}

async fn cmd_generate(
    request_path: PathBuf,
    models_dir_opt: Option<PathBuf>,
    residency_opt: Option<String>,
    set_params: Vec<String>,
    device: i32,
    batches: u32,
    batch_size: u32,
    output: PathBuf,
) -> Result<()> {
    if batches == 0 || batches > 64 {
        bail!("--batches must be between 1 and 64 (got {batches})");
    }
    if batch_size == 0 || batch_size > 16 {
        bail!("--batch-size must be between 1 and 16 (got {batch_size})");
    }

    let models_dir = models_dir_opt.unwrap_or_else(default_models_dir);
    let registry = RecipeRegistry::with_compiled_recipes();
    let mut req_file = MditRequestFile::from_file(&request_path)?;

    if let Some(r) = residency_opt {
        req_file.residency = r;
    } else if req_file.residency == "dit_resident" && batches == 1 {
        // Single-batch one-shot CLI defaults to stage_partitioned unless overridden via --residency.
        req_file.residency = "stage_partitioned".to_string();
    }
    let explicit_seed = explicit_seed_override(&set_params);
    apply_param_overrides(&mut req_file.params, &set_params)?;

    let total_images = (batches as usize) * (batch_size as usize);
    let is_multi_image = total_images > 1;
    let shared_batch_id: Option<String> = if is_multi_image {
        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        Some(format!("cli_{now_ms}_{:08x}", rand::rng().next_u32()))
    } else {
        None
    };

    if is_multi_image {
        println!(
            "[mdit] recipe={} residency={} batches={} batch_size={} (total={} images) request={}",
            req_file.recipe,
            req_file.residency,
            batches,
            batch_size,
            total_images,
            request_path.display()
        );
    } else {
        println!(
            "[mdit] recipe={} residency={} request={}",
            req_file.recipe,
            req_file.residency,
            request_path.display()
        );
    }

    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_sig = Arc::clone(&cancel);
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            println!("\n[mdit] SIGINT received — cancelling generation...");
            cancel_sig.store(true, Ordering::SeqCst);
        }
    });

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let load_req: LoadRecipeRequest = req_file.to_load_request();
    let params = req_file.params.clone();
    let output_c = output.clone();
    let shared_batch_id_c = shared_batch_id.clone();

    let t_wall0 = Instant::now();
    let run_res = tokio::task::spawn_blocking(move || {
        let reg_entry = registry.get(&load_req.recipe)?;
        let loaded = reg_entry.load(device, &models_dir, load_req, true)?;
        let models_json = loaded.models_json();
        let residency = loaded.residency().to_string();
        let recipe_id = loaded.id().to_string();
        let mut total_saved = 0usize;

        for batch_idx in 0..batches {
            if cancel.load(Ordering::SeqCst) {
                bail!("MDIT_CANCELLED: cancelled before batch {batch_idx}");
            }
            if is_multi_image {
                println!(
                    "[mdit] batch {}/{} (batch_size={})",
                    batch_idx + 1,
                    batches,
                    batch_size
                );
            }
            let batch_seeds: Vec<u64> = if is_multi_image {
                if let Some(base_seed) = explicit_seed {
                    let base_off = (batch_idx as u64) * (batch_size as u64);
                    (0..(batch_size as u64))
                        .map(|i| base_seed.wrapping_add(base_off + i))
                        .collect()
                } else {
                    let mut rng = rand::rng();
                    (0..batch_size)
                        .map(|_| rng.next_u64() & 0x7FFF_FFFF_FFFF_FFFF)
                        .collect()
                }
            } else {
                Vec::new()
            };

            let emit: Arc<dyn Fn(&str, Value) + Send + Sync> = Arc::new(move |ev, payload| {
                if ev == "progress" && payload["stage"] == "denoise" {
                    let bs_tag = if batch_size > 1 {
                        format!(" [bs={batch_size}]")
                    } else {
                        String::new()
                    };
                    println!(
                        "  step {}/{}{} ({:.2}s, progress={:.0}%)",
                        payload["step"].as_i64().unwrap_or(0),
                        payload["total_steps"].as_i64().unwrap_or(0),
                        bs_tag,
                        payload["step_ms"].as_f64().unwrap_or(0.0) / 1000.0,
                        payload["progress"].as_f64().unwrap_or(0.0) * 100.0,
                    );
                }
            });

            let req_id = format!("cli_b{batch_idx}");
            let out = loaded.generate(
                &req_id,
                &params,
                &GenerateContext {
                    output_dir: None,
                    allow_local_image_paths: true,
                    batch_seeds,
                },
                Arc::clone(&cancel),
                emit,
            )?;

            let created_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            let ext = output_c
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or(&out.image_format)
                .to_ascii_lowercase();
            let fmt = match ext.as_str() {
                "jpg" | "jpeg" => "jpeg",
                "webp" => "webp",
                _ => "png",
            };

            if out.images.is_empty() {
                bail!("Recipe produced no output image");
            }

            let t_save0 = Instant::now();
            let mut saved_paths: Vec<(PathBuf, usize, u64)> = Vec::with_capacity(out.images.len());
            for (img_idx, img) in out.images.iter().enumerate() {
                let global_idx = (batch_idx as usize) * (batch_size as usize) + img_idx;
                let dst_path = indexed_output_path(&output_c, global_idx, total_images);
                let mut per_params = out.resolved_params.clone();
                if let Some(obj) = per_params.as_object_mut() {
                    obj.insert("seed".into(), json!(img.seed));
                }
                let mut embed_meta = serde_json::to_value(MditRequestFile {
                    recipe: recipe_id.clone(),
                    residency: residency.clone(),
                    models: models_json.clone(),
                    params: per_params,
                })?;
                if let Some(obj) = embed_meta.as_object_mut() {
                    obj.insert("timings".into(), out.timings.clone());
                    obj.insert("created_at_ms".into(), json!(created_ms));
                    if let Some(ref bid) = shared_batch_id_c {
                        obj.insert(
                            "batch".into(),
                            json!({
                                "id": bid,
                                "index": global_idx,
                                "size": total_images,
                                "batch_index": batch_idx,
                                "batch_count": batches,
                            }),
                        );
                    }
                }
                let (img_bytes, _) = server::encode_image_bytes(
                    &img.rgb_u8,
                    out.width as u32,
                    out.height as u32,
                    fmt,
                    out.png_compress,
                    out.jpeg_quality,
                    Some(&embed_meta),
                )?;
                std::fs::write(&dst_path, &img_bytes)?;
                saved_paths.push((dst_path, img_bytes.len(), img.seed));
                total_saved += 1;
            }
            let save_ms = t_save0.elapsed().as_secs_f64() * 1000.0;

            let tm = &out.timings;
            let total_ms = tm["total_ms"].as_f64().unwrap_or(0.0);
            let vae_enc_ms = tm["vae_encode_ms"].as_f64().unwrap_or(0.0);
            let ref_kv_ms = tm["preprocess_refs_ms"].as_f64().unwrap_or(0.0);
            for (path, nbytes, seed) in &saved_paths {
                println!(
                    "[mdit] saved {} ({:.2} MB, {}x{}, seed={})",
                    path.display(),
                    *nbytes as f64 / 1e6,
                    out.width,
                    out.height,
                    seed,
                );
            }
            if vae_enc_ms > 0.0 {
                let ref_kv_part = if ref_kv_ms > 0.0 {
                    format!(", ref_kv={ref_kv_ms:.1}ms")
                } else {
                    String::new()
                };
                println!(
                    "  Stage 0 (VAE Enc): encode={:.1}ms\n  \
                     Stage 1 (Text):    load={:.2}s, encode={:.1}ms\n  \
                     Stage 2 (DiT):     load+lora={:.2}s, cond={:.1}ms{}, graph_cap={:.1}ms, denoise={:.2}s\n  \
                     Stage 3 (VAE Dec): load={:.2}s, decode={:.2}s\n  \
                     Image save:        {:.2}s\n  \
                     TOTAL (batch):     {:.2}s  (with save: {:.2}s)",
                    vae_enc_ms,
                    tm["load_text_ms"].as_f64().unwrap_or(0.0) / 1e3,
                    tm["encode_text_ms"].as_f64().unwrap_or(0.0),
                    tm["load_dit_ms"].as_f64().unwrap_or(0.0) / 1e3,
                    tm["prepare_cond_ms"].as_f64().unwrap_or(0.0),
                    ref_kv_part,
                    tm["graph_capture_ms"].as_f64().unwrap_or(0.0),
                    tm["denoise_ms"].as_f64().unwrap_or(0.0) / 1e3,
                    tm["load_vae_ms"].as_f64().unwrap_or(0.0) / 1e3,
                    tm["vae_decode_ms"].as_f64().unwrap_or(0.0) / 1e3,
                    save_ms / 1e3,
                    total_ms / 1e3,
                    (total_ms + save_ms) / 1e3,
                );
            } else {
                println!(
                    "  Stage 1 (Text):   load={:.2}s, encode={:.1}ms\n  \
                     Stage 2 (DiT):    load+lora={:.2}s, cond={:.1}ms, graph_cap={:.1}ms, denoise={:.2}s\n  \
                     Stage 3 (VAE):    load={:.2}s, decode={:.2}s\n  \
                     Image save:       {:.2}s\n  \
                     TOTAL (batch):    {:.2}s  (with save: {:.2}s)",
                    tm["load_text_ms"].as_f64().unwrap_or(0.0) / 1e3,
                    tm["encode_text_ms"].as_f64().unwrap_or(0.0),
                    tm["load_dit_ms"].as_f64().unwrap_or(0.0) / 1e3,
                    tm["prepare_cond_ms"].as_f64().unwrap_or(0.0),
                    tm["graph_capture_ms"].as_f64().unwrap_or(0.0),
                    tm["denoise_ms"].as_f64().unwrap_or(0.0) / 1e3,
                    tm["load_vae_ms"].as_f64().unwrap_or(0.0) / 1e3,
                    tm["vae_decode_ms"].as_f64().unwrap_or(0.0) / 1e3,
                    save_ms / 1e3,
                    total_ms / 1e3,
                    (total_ms + save_ms) / 1e3,
                );
            }
        }
        Ok::<_, anyhow::Error>(total_saved)
    })
    .await?;

    match run_res {
        Ok(total_saved) => {
            if is_multi_image {
                let wall_s = t_wall0.elapsed().as_secs_f64();
                println!(
                    "[mdit] finished {total_saved} images ({batches}x{batch_size}) in {:.2}s ({:.2}s/img)",
                    wall_s,
                    wall_s / (total_saved.max(1) as f64),
                );
            }
            Ok(())
        }
        Err(e) if is_cancelled_err(&e) => {
            println!("[mdit] generation cancelled cleanly.");
            Ok(())
        }
        Err(e) => Err(e),
    }
}

async fn cmd_serve(
    host: String,
    port: u16,
    models_dir_opt: Option<PathBuf>,
    output_dir: PathBuf,
    device: i32,
    preload_request: Option<PathBuf>,
    residency_opt: Option<String>,
    open_browser: bool,
) -> Result<()> {
    let models_dir = models_dir_opt.unwrap_or_else(default_models_dir);
    let registry = RecipeRegistry::with_compiled_recipes();
    let state = Arc::new(server::ServerState::new(
        registry,
        device,
        models_dir,
        Some(output_dir),
    )?);

    if let Some(req_path) = preload_request {
        let mut req_file = MditRequestFile::from_file(&req_path)?;
        if let Some(r) = residency_opt {
            req_file.residency = r;
        }
        state.load_recipe(req_file.to_load_request(), true).await?;
    }

    server::run_server(state, &host, port, open_browser).await
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Info { device } => cmd_info(device),
        Commands::Export {
            src,
            dst,
            device,
            keep_vision,
        } => cmd_export(src, dst, device, keep_vision),
        Commands::BenchGemm { device, mode } => cmd_bench_gemm(device, mode.as_deref()),
        Commands::Generate {
            request,
            models_dir,
            residency,
            set_params,
            device,
            batches,
            batch_size,
            output,
        } => {
            cmd_generate(
                request,
                models_dir,
                residency,
                set_params,
                device,
                batches,
                batch_size,
                output,
            )
            .await
        }
        Commands::Serve {
            host,
            port,
            models_dir,
            output_dir,
            device,
            preload_request,
            residency,
            open,
        } => {
            cmd_serve(
                host,
                port,
                models_dir,
                output_dir,
                device,
                preload_request,
                residency,
                open,
            )
            .await
        }
    }
}
