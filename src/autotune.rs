use crate::ffi::core::{ffi as core_ffi, TuneProgressSink};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

const CACHE_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CachedAutotuneEntry {
    pub op: String,
    pub arch: u16,
    pub m_bucket: i32,
    pub n: i32,
    pub k: i32,
    pub flags: u32,
    pub cfg_a: u8,
    pub cfg_b: u8,
    pub best_ms: f32,
    pub baseline_ms: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutotuneCacheFile {
    pub version: u32,
    pub device_signature: String,
    pub device_name: String,
    pub arch: i32,
    pub sm_count: i32,
    pub l2_cache_bytes: i32,
    pub max_smem_per_block_optin: i32,
    pub entries: Vec<CachedAutotuneEntry>,
}

pub struct AutotuneInitSummary {
    pub cache_path: PathBuf,
    pub loaded_entries: usize,
    pub online: bool,
}

impl From<&core_ffi::AutotuneEntryFfi> for CachedAutotuneEntry {
    fn from(e: &core_ffi::AutotuneEntryFfi) -> Self {
        Self {
            op: e.op_name.clone(),
            arch: e.arch,
            m_bucket: e.m_bucket,
            n: e.n,
            k: e.k,
            flags: e.flags,
            cfg_a: e.cfg_a,
            cfg_b: e.cfg_b,
            best_ms: e.best_ms,
            baseline_ms: e.baseline_ms,
        }
    }
}

impl From<&CachedAutotuneEntry> for core_ffi::AutotuneEntryFfi {
    fn from(e: &CachedAutotuneEntry) -> Self {
        Self {
            op_name: e.op.clone(),
            arch: e.arch,
            m_bucket: e.m_bucket,
            n: e.n,
            k: e.k,
            flags: e.flags,
            cfg_a: e.cfg_a,
            cfg_b: e.cfg_b,
            best_ms: e.best_ms,
            baseline_ms: e.baseline_ms,
        }
    }
}

pub fn default_cache_dir() -> PathBuf {
    if let Ok(v) = std::env::var("MDIT_AUTOTUNE_CACHE_DIR") {
        if !v.trim().is_empty() {
            return PathBuf::from(v.trim());
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            if !local.trim().is_empty() {
                return PathBuf::from(local).join("mdit").join("autotune");
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
            if !xdg.trim().is_empty() {
                return PathBuf::from(xdg).join("mdit").join("autotune");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home)
                    .join(".cache")
                    .join("mdit")
                    .join("autotune");
            }
        }
    }
    PathBuf::from(".mdit_cache").join("autotune")
}

pub fn resolve_cache_path(signature: &str, explicit: Option<&Path>) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    if let Ok(v) = std::env::var("MDIT_AUTOTUNE_CACHE") {
        if !v.trim().is_empty() {
            return PathBuf::from(v.trim());
        }
    }
    default_cache_dir().join(format!("{signature}.json"))
}

fn read_cache_file(path: &Path) -> Result<Option<AutotuneCacheFile>> {
    if !path.is_file() {
        return Ok(None);
    }
    let raw = fs::read_to_string(path)
        .with_context(|| format!("Failed to read autotune cache {}", path.display()))?;
    let parsed: AutotuneCacheFile = serde_json::from_str(&raw)
        .with_context(|| format!("Invalid autotune cache JSON in {}", path.display()))?;
    if parsed.version != CACHE_SCHEMA_VERSION {
        return Ok(None);
    }
    Ok(Some(parsed))
}

fn write_cache_file(path: &Path, doc: &AutotuneCacheFile) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!("Failed to create autotune cache dir {}", parent.display())
            })?;
        }
    }
    let text = serde_json::to_string_pretty(doc)?;
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, text.as_bytes())
        .with_context(|| format!("Failed to write {}", tmp.display()))?;
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp, path)
        .with_context(|| format!("Failed to commit autotune cache {}", path.display()))?;
    Ok(())
}

fn merge_entries(
    existing: &[CachedAutotuneEntry],
    updates: &[CachedAutotuneEntry],
) -> Vec<CachedAutotuneEntry> {
    let mut map: BTreeMap<(String, u16, i32, i32, i32, u32), CachedAutotuneEntry> =
        BTreeMap::new();
    for e in existing.iter().chain(updates.iter()) {
        map.insert(
            (e.op.clone(), e.arch, e.m_bucket, e.n, e.k, e.flags),
            e.clone(),
        );
    }
    map.into_values().collect()
}

pub fn env_autotune_online() -> bool {
    std::env::var("MDIT_AUTOTUNE")
        .map(|v| {
            let s = v.trim();
            !s.is_empty() && s != "0" && !s.eq_ignore_ascii_case("false")
        })
        .unwrap_or(false)
}

/// Initialize the C++ AutotuneRegistry for `device` by loading any cached
/// tuning file for this GPU signature and applying the requested mode.
pub fn init_for_device(
    device: i32,
    online_flag: bool,
    explicit_cache: Option<&Path>,
) -> Result<AutotuneInitSummary> {
    let prof = core_ffi::query_device_profile(device)?;
    let cache_path = resolve_cache_path(&prof.signature, explicit_cache);
    let online = online_flag || env_autotune_online();

    let mut loaded = 0usize;
    match read_cache_file(&cache_path) {
        Ok(Some(doc)) if doc.arch == prof.arch => {
            let ffi_entries: Vec<core_ffi::AutotuneEntryFfi> = doc
                .entries
                .iter()
                .filter(|e| e.arch as i32 == prof.arch)
                .map(core_ffi::AutotuneEntryFfi::from)
                .collect();
            if !ffi_entries.is_empty() {
                loaded = core_ffi::autotune_load_entries(&ffi_entries)?;
            }
        }
        Ok(_) => {}
        Err(e) => {
            eprintln!("[autotune] ignoring unreadable cache {}: {e}", cache_path.display());
        }
    }

    // 1 = CACHE_ONLY, 2 = ONLINE
    core_ffi::autotune_set_mode(if online { 2 } else { 1 });
    Ok(AutotuneInitSummary {
        cache_path,
        loaded_entries: loaded,
        online,
    })
}

/// Flush newly discovered online autotune entries back to disk if any were added.
pub fn flush_if_dirty(device: i32, explicit_cache: Option<&Path>) -> Result<bool> {
    if !core_ffi::autotune_take_dirty_flag() {
        return Ok(false);
    }
    let prof = core_ffi::query_device_profile(device)?;
    let cache_path = resolve_cache_path(&prof.signature, explicit_cache);
    let exported = core_ffi::autotune_export_entries();
    let updates: Vec<CachedAutotuneEntry> = exported
        .iter()
        .filter(|e| e.arch as i32 == prof.arch)
        .map(CachedAutotuneEntry::from)
        .collect();
    let existing = read_cache_file(&cache_path)
        .ok()
        .flatten()
        .map(|d| d.entries)
        .unwrap_or_default();
    let merged = merge_entries(&existing, &updates);
    let doc = AutotuneCacheFile {
        version: CACHE_SCHEMA_VERSION,
        device_signature: prof.signature,
        device_name: prof.name,
        arch: prof.arch,
        sm_count: prof.sm_count,
        l2_cache_bytes: prof.l2_cache_bytes,
        max_smem_per_block_optin: prof.max_smem_per_block_optin,
        entries: merged,
    };
    write_cache_file(&cache_path, &doc)?;
    Ok(true)
}

pub fn run_tune_cli(
    device: i32,
    scope: &str,
    quick: bool,
    warmup: i32,
    iters: i32,
    explicit_output: Option<PathBuf>,
) -> Result<()> {
    let prof = core_ffi::query_device_profile(device)?;
    let cache_path = resolve_cache_path(&prof.signature, explicit_output.as_deref());

    println!("mdit GPU autotuner");
    println!(
        "  Device:     cuda:{} ({}, SM{}, {} SMs, {} MB L2, {} KiB SMEM/block)",
        prof.device_id,
        prof.name,
        prof.arch,
        prof.sm_count,
        prof.l2_cache_bytes / (1024 * 1024),
        prof.max_smem_per_block_optin / 1024
    );
    println!("  Signature:  {}", prof.signature);
    println!("  Scope:      {scope} (quick={quick}, warmup={warmup}, iters={iters})");
    println!("  Cache file: {}", cache_path.display());

    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_sig = Arc::clone(&cancel);
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            cancel_sig.store(true, Ordering::SeqCst);
            eprintln!("\n[autotune] Ctrl-C received; finishing current kernel and saving partial results...");
        }
    });

    let t0 = Instant::now();
    let mut sink = TuneProgressSink::new(
        Arc::clone(&cancel),
        |done, total, label, best_cfg, best_ms, base_ms| {
            let gain = if base_ms > 0.0 {
                (base_ms - best_ms) / base_ms * 100.0
            } else {
                0.0
            };
            println!(
                "  [{done:2}/{total:2}] {label:26} -> {best_cfg:28}  {best_ms:7.3} ms (base {base_ms:7.3} ms, {gain:+5.1}%)"
            );
        },
    );

    let results = core_ffi::run_device_autotune(device, scope, quick, warmup, iters, &mut sink)?;
    let elapsed = t0.elapsed().as_secs_f64();

    let updates: Vec<CachedAutotuneEntry> = results
        .iter()
        .map(|r| CachedAutotuneEntry::from(&r.entry))
        .collect();
    let existing = read_cache_file(&cache_path)
        .ok()
        .flatten()
        .filter(|d| d.arch == prof.arch)
        .map(|d| d.entries)
        .unwrap_or_default();
    let merged = merge_entries(&existing, &updates);
    let total_entries = merged.len();

    let doc = AutotuneCacheFile {
        version: CACHE_SCHEMA_VERSION,
        device_signature: prof.signature,
        device_name: prof.name,
        arch: prof.arch,
        sm_count: prof.sm_count,
        l2_cache_bytes: prof.l2_cache_bytes,
        max_smem_per_block_optin: prof.max_smem_per_block_optin,
        entries: merged,
    };
    write_cache_file(&cache_path, &doc)?;

    let mut base_sum = 0.0f64;
    let mut best_sum = 0.0f64;
    for r in &results {
        base_sum += r.entry.baseline_ms as f64;
        best_sum += r.entry.best_ms as f64;
    }
    let avg_gain = if base_sum > 0.0 {
        (base_sum - best_sum) / base_sum * 100.0
    } else {
        0.0
    };
    println!(
        "\n[autotune] tuned {} shapes in {:.1}s (aggregate {:.3} ms -> {:.3} ms, {:+.1}% vs heuristic). Saved {} total entries to {}",
        results.len(),
        elapsed,
        base_sum,
        best_sum,
        avg_gain,
        total_entries,
        cache_path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn autotune_cache_json_roundtrip_and_merge() {
        let dir = std::env::temp_dir().join(format!(
            "mdit_autotune_test_{}",
            std::process::id()
        ));
        let path = dir.join("sm120_test.json");
        let e1 = CachedAutotuneEntry {
            op: "int8_gemm".to_string(),
            arch: 120,
            m_bucket: 4096,
            n: 16128,
            k: 5376,
            flags: 0,
            cfg_a: 3,
            cfg_b: 8,
            best_ms: 1.25,
            baseline_ms: 1.40,
        };
        let e2 = CachedAutotuneEntry {
            op: "nvfp4_w4a4".to_string(),
            arch: 120,
            m_bucket: 4096,
            n: 6144,
            k: 6144,
            flags: 0,
            cfg_a: 8,
            cfg_b: 0,
            best_ms: 0.42,
            baseline_ms: 0.45,
        };
        let doc = AutotuneCacheFile {
            version: CACHE_SCHEMA_VERSION,
            device_signature: "sm120_test_36sm_32ml2".to_string(),
            device_name: "Test GPU".to_string(),
            arch: 120,
            sm_count: 36,
            l2_cache_bytes: 32 * 1024 * 1024,
            max_smem_per_block_optin: 101376,
            entries: vec![e1.clone()],
        };
        write_cache_file(&path, &doc).expect("write cache");
        let loaded = read_cache_file(&path)
            .expect("read cache")
            .expect("some cache");
        assert_eq!(loaded.entries.len(), 1);
        assert_eq!(loaded.entries[0].cfg_a, 3);

        let mut e1_updated = e1.clone();
        e1_updated.cfg_b = 16;
        let merged = merge_entries(&loaded.entries, &[e1_updated, e2]);
        assert_eq!(merged.len(), 2);
        let found_int8 = merged.iter().find(|e| e.op == "int8_gemm").unwrap();
        assert_eq!(found_int8.cfg_b, 16);

        let _ = fs::remove_file(&path);
        let _ = fs::remove_dir(&dir);
    }

    #[test]
    #[ignore]
    fn gpu_verify_int8_gemm_tiles_match_cpu_reference() {
        let worst = core_ffi::verify_int8_gemm_tiles(0).expect("verify int8 gemm tiles");
        assert!(
            worst <= 1e-4,
            "INT8 GEMM tile mismatch vs exact CPU BF16 reference: max_abs={worst}"
        );
    }
}
