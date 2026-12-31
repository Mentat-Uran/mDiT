use anyhow::{anyhow, bail, Context, Result};
use base64::Engine as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

const REF_BASE_SHORT_EDGE: f64 = 768.0;
const REF_MAX_PIXELS: f64 = 768.0 * 1344.0;
const CANVAS_MULTIPLE: i32 = 32;
const TARGET_VIDEO_FPS: i32 = 24;
const TARGET_AUDIO_SR: i32 = 32000;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Decoded reference audio in 32 kHz stereo interleaved FP32 PCM.
pub struct LoadedAudio {
    pub pcm_interleaved: Vec<f32>,
    pub summary: String,
}

/// Decoded reference video at 24 fps (`frames = 17k + 5`, `width/height % 32 == 0`),
/// plus optional paired soundtrack decoded at 32 kHz stereo FP32 PCM.
pub struct LoadedVideo {
    pub width: i32,
    pub height: i32,
    pub frames: i32,
    pub rgb8: Vec<u8>,
    pub audio_pcm_f32: Vec<f32>,
    pub summary: String,
}

struct TempMediaFile {
    path: PathBuf,
}

impl Drop for TempMediaFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn safe_contained_output_file(dir: &Path, filename: &str) -> Result<PathBuf> {
    if filename.is_empty()
        || filename.contains('\\')
        || filename.contains("..")
        || filename.contains('\0')
        || filename.contains(':')
    {
        bail!("Invalid gallery media filename: {filename}");
    }
    let parts: Vec<&str> = filename.split('/').collect();
    if parts.len() > 2
        || parts
            .iter()
            .any(|p| p.is_empty() || p.starts_with('.') || *p == "..")
    {
        bail!("Invalid gallery media filename: {filename}");
    }
    let root = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    let dest = if parts.len() == 1 {
        let d = root.join(parts[0]);
        if d.parent() != Some(root.as_path()) {
            bail!("Gallery media path escapes output directory: {filename}");
        }
        d
    } else {
        let sub = root.join(parts[0]);
        let d = sub.join(parts[1]);
        if d.parent() != Some(sub.as_path()) || sub.parent() != Some(root.as_path()) {
            bail!("Gallery media path escapes output directory: {filename}");
        }
        d
    };
    if !dest.is_file() {
        bail!("Gallery media file not found: {filename}");
    }
    Ok(dest)
}

fn guess_ext_from_mime(header: &str, fallback: &str) -> &'static str {
    let h = header.to_ascii_lowercase();
    if h.contains("video/mp4") {
        "mp4"
    } else if h.contains("video/webm") {
        "webm"
    } else if h.contains("video/x-matroska") || h.contains("video/mkv") {
        "mkv"
    } else if h.contains("video/quicktime") {
        "mov"
    } else if h.contains("audio/wav") || h.contains("audio/x-wav") {
        "wav"
    } else if h.contains("audio/mpeg") || h.contains("audio/mp3") {
        "mp3"
    } else if h.contains("audio/flac") {
        "flac"
    } else if h.contains("audio/ogg") {
        "ogg"
    } else if h.contains("audio/mp4") || h.contains("audio/m4a") || h.contains("audio/aac") {
        "m4a"
    } else if fallback == "mp4" {
        "mp4"
    } else {
        "bin"
    }
}

/// Resolve a media input (`data:...;base64,...`, `output:<name>`, or local path on CLI)
/// to an on-disk path (plus RAII temp guard if materialized from base64).
fn resolve_media_path(
    raw: &str,
    output_dir: Option<&Path>,
    allow_local_paths: bool,
    fallback_ext: &str,
) -> Result<(PathBuf, Option<TempMediaFile>, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("Media input cannot be empty.");
    }
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((header, payload)) = rest.split_once(',') else {
            bail!("Invalid data URL media input (missing comma separator).");
        };
        if !header.to_ascii_lowercase().contains(";base64") {
            bail!("Only base64-encoded data:... URLs are supported.");
        }
        let cleaned: String = payload.chars().filter(|c| !c.is_whitespace()).collect();
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(cleaned)
            .map_err(|e| anyhow!("Failed to decode base64 media data: {e}"))?;
        let ext = guess_ext_from_mime(header, fallback_ext);
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let tmp_path = std::env::temp_dir().join(format!("mdit_ref_{pid}_{id}.{ext}"));
        fs::write(&tmp_path, &decoded)
            .with_context(|| format!("write temp media file {}", tmp_path.display()))?;
        let summary = format!("[uploaded {ext} {:.1} KB]", decoded.len() as f64 / 1024.0);
        Ok((tmp_path.clone(), Some(TempMediaFile { path: tmp_path }), summary))
    } else if let Some(fname) = trimmed.strip_prefix("output:") {
        let dir = output_dir.ok_or_else(|| {
            anyhow!("Cannot resolve 'output:{fname}': output directory is not configured.")
        })?;
        let path = safe_contained_output_file(dir, fname.trim())?;
        Ok((path, None, format!("output:{}", fname.trim())))
    } else {
        if !allow_local_paths {
            bail!(
                "Local filesystem media paths are not allowed via HTTP API; upload as data:...;base64,... or reference output:<filename>."
            );
        }
        let path = PathBuf::from(trimmed);
        if !path.is_file() {
            bail!("Input media file not found: {}", path.display());
        }
        let fname = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| trimmed.to_string());
        Ok((path, None, fname))
    }
}

/// ComfyUI `adapt_canvas`: 768 short-edge with 768*1344 area cap, rounded to multiple of 32,
/// never upscaling beyond original pixel area.
pub fn adapt_ref_video_canvas(vw: i32, vh: i32) -> (i32, i32) {
    let w = (vw.max(32)) as f64;
    let h = (vh.max(32)) as f64;
    let ratio = w / h;
    let (mut nom_w, mut nom_h) = if ratio >= 1.0 {
        (REF_BASE_SHORT_EDGE * ratio, REF_BASE_SHORT_EDGE)
    } else {
        (REF_BASE_SHORT_EDGE, REF_BASE_SHORT_EDGE / ratio)
    };
    if nom_w * nom_h > REF_MAX_PIXELS {
        let s = (REF_MAX_PIXELS / (nom_w * nom_h)).sqrt();
        nom_w *= s;
        nom_h *= s;
    }
    let round32 = |v: f64| -> i32 {
        let m = CANVAS_MULTIPLE as f64;
        ((v / m).round() as i32 * CANVAS_MULTIPLE).max(CANVAS_MULTIPLE)
    };
    let cw = round32(nom_w);
    let ch = round32(nom_h);
    if (vw as i64) * (vh as i64) < (cw as i64) * (ch as i64) {
        (round32(w), round32(h))
    } else {
        (cw, ch)
    }
}

fn probe_video_stream(path: &Path) -> Result<(i32, i32, bool)> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .stdin(Stdio::null())
        .output()
        .context("Failed to execute ffprobe (ensure ffmpeg/ffprobe is in PATH)")?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!("ffprobe failed on {}: {}", path.display(), stderr.trim());
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut vw = 0i32;
    let mut vh = 0i32;
    let mut has_audio = false;
    for line in stdout.lines() {
        let cols: Vec<&str> = line.trim().split(',').collect();
        if cols.is_empty() {
            continue;
        }
        if cols[0] == "video" && cols.len() >= 3 && vw == 0 {
            vw = cols[1].trim().parse::<i32>().unwrap_or(0);
            vh = cols[2].trim().parse::<i32>().unwrap_or(0);
        } else if cols[0] == "audio" {
            has_audio = true;
        }
    }
    if vw <= 0 || vh <= 0 {
        bail!("No valid video stream found in {}", path.display());
    }
    Ok((vw, vh, has_audio))
}

fn decode_audio_from_path(path: &Path, max_sec: f32) -> Result<Vec<f32>> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-nostdin", "-i"]).arg(path);
    if max_sec > 0.0 && max_sec.is_finite() {
        cmd.args(["-t", &format!("{max_sec:.3}")]);
    }
    cmd.args([
        "-vn",
        "-ac",
        "2",
        "-ar",
        &TARGET_AUDIO_SR.to_string(),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ])
    .stdin(Stdio::null());
    let out = cmd
        .output()
        .context("Failed to execute ffmpeg for audio decoding")?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!("ffmpeg audio decode failed: {}", stderr.trim());
    }
    let n_f32 = out.stdout.len() / 4;
    let n_even = n_f32 & !1usize; // stereo pairs
    let mut pcm = Vec::with_capacity(n_even);
    for chunk in out.stdout[..n_even * 4].chunks_exact(4) {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        pcm.push(v.clamp(-1.0, 1.0));
    }
    Ok(pcm)
}

/// Decode a standalone reference audio input to 32 kHz stereo FP32 PCM.
pub fn decode_audio_spec(
    raw: &str,
    output_dir: Option<&Path>,
    allow_local_paths: bool,
    max_sec: f32,
) -> Result<LoadedAudio> {
    let (path, _tmp_guard, summary) =
        resolve_media_path(raw, output_dir, allow_local_paths, "wav")?;
    let pcm = decode_audio_from_path(&path, max_sec)?;
    if pcm.is_empty() {
        bail!("Decoded reference audio is empty: {summary}");
    }
    Ok(LoadedAudio {
        pcm_interleaved: pcm,
        summary,
    })
}

/// Decode a reference video at 24 fps scaled to ComfyUI's adapted canvas
/// (snapped down to `17k + 5 >= 5` frames), plus its paired soundtrack if present.
pub fn decode_video_spec(
    raw: &str,
    output_dir: Option<&Path>,
    allow_local_paths: bool,
    max_frames: i32,
    extract_audio: bool,
) -> Result<LoadedVideo> {
    let (path, _tmp_guard, summary) =
        resolve_media_path(raw, output_dir, allow_local_paths, "mp4")?;
    let (orig_w, orig_h, has_audio) = probe_video_stream(&path)?;
    let (cw, ch) = adapt_ref_video_canvas(orig_w, orig_h);
    let max_f = max_frames.clamp(5, 362);

    let vf = format!("fps={TARGET_VIDEO_FPS},scale={cw}:{ch}:flags=lanczos");
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-i"])
        .arg(&path)
        .args([
            "-an",
            "-vf",
            &vf,
            "-vframes",
            &max_f.to_string(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .output()
        .context("Failed to execute ffmpeg for reference video decoding")?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!("ffmpeg video decode failed: {}", stderr.trim());
    }

    let frame_bytes = (cw as usize) * (ch as usize) * 3;
    let decoded_frames = (out.stdout.len() / frame_bytes) as i32;
    if decoded_frames < 5 {
        bail!(
            "MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps), got {decoded_frames}"
        );
    }
    // Snap down to 17k + 5 grid (exact ComfyUI MiniMaxH3ReferenceToVideo rule).
    let mut kept_frames = decoded_frames.min(max_f);
    while kept_frames % 17 != 5 {
        kept_frames -= 1;
    }
    let rgb8 = out.stdout[..(kept_frames as usize) * frame_bytes].to_vec();

    let audio_pcm_f32 = if extract_audio && has_audio {
        let dur_sec = (kept_frames as f32) / (TARGET_VIDEO_FPS as f32);
        decode_audio_from_path(&path, dur_sec).unwrap_or_default()
    } else {
        Vec::new()
    };

    Ok(LoadedVideo {
        width: cw,
        height: ch,
        frames: kept_frames,
        rgb8,
        audio_pcm_f32,
        summary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapt_ref_video_canvas_matches_comfyui_rules() {
        assert_eq!(adapt_ref_video_canvas(1920, 1080), (1344, 768));
        assert_eq!(adapt_ref_video_canvas(1080, 1920), (768, 1344));
        assert_eq!(adapt_ref_video_canvas(1024, 1024), (768, 768));
        // Smaller than 768*1344 area: never upscaled, rounded to 32.
        assert_eq!(adapt_ref_video_canvas(640, 360), (640, 352));
    }
}
