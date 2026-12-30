use anyhow::{anyhow, bail, Context, Result};
use rand::RngCore;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn ffmpeg_bin() -> String {
    std::env::var("MDIT_FFMPEG_BIN")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "ffmpeg".to_string())
}

#[derive(Debug, Clone, Default)]
pub struct VideoEncodeOptions {
    /// "mp4" | "mkv"
    pub container: String,
    /// "auto" | "hevc_nvenc" | "h264_nvenc" | "libx265" | "libx264"
    pub encoder: String,
    /// Optional extra ffmpeg output arguments (e.g. "-cq 16 -preset p7").
    pub extra_args: String,
}

impl VideoEncodeOptions {
    pub fn normalized_container(&self) -> &'static str {
        match self.container.trim().to_ascii_lowercase().as_str() {
            "mkv" | "matroska" => "mkv",
            _ => "mp4",
        }
    }

    pub fn is_mp4(&self) -> bool {
        self.normalized_container() == "mp4"
    }

    pub fn mime_type(&self) -> &'static str {
        if self.is_mp4() {
            "video/mp4"
        } else {
            "video/x-matroska"
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VideoCodecChoice {
    HevcNvenc,
    H264Nvenc,
    Libx265,
    Libx264,
}

pub fn parse_extra_ffmpeg_args(raw: &str) -> Result<Vec<String>> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for ch in raw.chars() {
        match quote {
            Some(q) if ch == q => {
                quote = None;
            }
            Some(_) => cur.push(ch),
            None if ch == '\'' || ch == '"' => {
                quote = Some(ch);
            }
            None if ch.is_whitespace() => {
                if !cur.is_empty() {
                    tokens.push(std::mem::take(&mut cur));
                }
            }
            None => cur.push(ch),
        }
    }
    if quote.is_some() {
        bail!("Unclosed quote in 'ffmpeg_args'.");
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    for tok in &tokens {
        let lower = tok.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "-i" | "-filter_complex" | "-lavfi" | "-filter_complex_script" | "-y" | "-n"
        ) {
            bail!("Disallowed flag '{tok}' in 'ffmpeg_args'.");
        }
    }
    Ok(tokens)
}

fn quote_bash_arg(s: &str) -> String {
    if !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.:/+=,".contains(&b))
    {
        return s.to_string();
    }
    format!("'{}'", s.replace('\'', "'\\''"))
}

fn quote_ps_arg(s: &str) -> String {
    if !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.:/+=,".contains(&b))
    {
        return s.to_string();
    }
    format!("'{}'", s.replace('\'', "''"))
}

fn probe_hevc_nvenc(bin: &str) -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        Command::new(bin)
            .args([
                "-y",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=256x256:d=0.05:r=24",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "hevc_nvenc",
                "-preset",
                "p7",
                "-tune",
                "hq",
                "-rc",
                "vbr",
                "-cq",
                "18",
                "-b:v",
                "0",
                "-f",
                "null",
                "-",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    })
}

fn select_video_codec(bin: &str, encoder_override: &str) -> VideoCodecChoice {
    let trimmed = encoder_override.trim();
    let pref = if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("auto") {
        trimmed.to_ascii_lowercase()
    } else {
        std::env::var("MDIT_VIDEO_ENCODER")
            .ok()
            .unwrap_or_else(|| "auto".to_string())
            .trim()
            .to_ascii_lowercase()
    };
    match pref.as_str() {
        "nvenc" | "hevc_nvenc" => VideoCodecChoice::HevcNvenc,
        "h264_nvenc" => VideoCodecChoice::H264Nvenc,
        "x265" | "libx265" => VideoCodecChoice::Libx265,
        "x264" | "libx264" => VideoCodecChoice::Libx264,
        _ => {
            if probe_hevc_nvenc(bin) {
                VideoCodecChoice::HevcNvenc
            } else {
                VideoCodecChoice::Libx265
            }
        }
    }
}

fn video_codec_args(choice: VideoCodecChoice, is_mp4: bool) -> Vec<&'static str> {
    let mut args: Vec<&'static str> = match choice {
        VideoCodecChoice::HevcNvenc => vec![
            "-c:v",
            "hevc_nvenc",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "p7",
            "-tune",
            "hq",
            "-rc",
            "vbr",
            "-cq",
            "18",
            "-b:v",
            "0",
            "-multipass",
            "fullres",
            "-spatial-aq",
            "1",
            "-temporal-aq",
            "1",
        ],
        VideoCodecChoice::H264Nvenc => vec![
            "-c:v",
            "h264_nvenc",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "p7",
            "-tune",
            "hq",
            "-rc",
            "vbr",
            "-cq",
            "16",
            "-b:v",
            "0",
            "-multipass",
            "fullres",
            "-spatial-aq",
            "1",
            "-temporal-aq",
            "1",
        ],
        VideoCodecChoice::Libx265 => vec![
            "-c:v",
            "libx265",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "medium",
        ],
        VideoCodecChoice::Libx264 => vec![
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "16",
            "-preset",
            "slow",
        ],
    };
    if is_mp4 && matches!(choice, VideoCodecChoice::HevcNvenc | VideoCodecChoice::Libx265) {
        args.extend_from_slice(&["-tag:v", "hvc1"]);
    }
    args
}

const BT709_COLOR_TAGS: &[&str] = &[
    "-color_range",
    "tv",
    "-colorspace",
    "bt709",
    "-color_primaries",
    "bt709",
    "-color_trc",
    "bt709",
];

/// Mux raw RGB24 frames `[frames, height, width, 3]` + optional interleaved FP32 stereo PCM
/// + optional standard container metadata (`-f ffmetadata`) into `.mp4` or `.mkv`.
#[allow(clippy::too_many_arguments)]
pub fn encode_video_bytes(
    rgb_u8: &[u8],
    width: u32,
    height: u32,
    frames: u32,
    source_fps: u32,
    output_fps: u32,
    audio_pcm_f32: &[f32],
    audio_sample_rate: u32,
    audio_channels: u32,
    encode_opts: &VideoEncodeOptions,
    metadata: Option<&serde_json::Value>,
) -> Result<Vec<u8>> {
    if width == 0 || height == 0 || frames == 0 || source_fps == 0 {
        bail!(
            "Invalid video dimensions/frame rate: {width}x{height} frames={frames} fps={source_fps}"
        );
    }
    let out_fps = if output_fps > 0 { output_fps } else { source_fps };
    let container_ext = encode_opts.normalized_container();
    let is_mp4 = encode_opts.is_mp4();
    let extra_tokens = parse_extra_ffmpeg_args(&encode_opts.extra_args)?;
    let expected_rgb = (frames as usize) * (height as usize) * (width as usize) * 3;
    if rgb_u8.len() != expected_rgb {
        bail!(
            "RGB frame buffer size mismatch: got {}, expected {} ({frames}x{height}x{width}x3)",
            rgb_u8.len(),
            expected_rgb
        );
    }

    let tmp_dir = std::env::temp_dir();
    let tag = format!(
        "mdit_{}_{:08x}",
        std::process::id(),
        rand::rng().next_u32()
    );
    let out_path = tmp_dir.join(format!("{tag}.{container_ext}"));
    let _out_guard = TempFileGuard(out_path.clone());

    let has_audio = !audio_pcm_f32.is_empty() && audio_sample_rate > 0 && audio_channels > 0;
    let audio_guard = if has_audio {
        let pcm_path = tmp_dir.join(format!("{tag}.f32le"));
        let mut f = fs::File::create(&pcm_path)
            .with_context(|| format!("create temp audio file {}", pcm_path.display()))?;
        let pcm_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                audio_pcm_f32.as_ptr() as *const u8,
                std::mem::size_of_val(audio_pcm_f32),
            )
        };
        f.write_all(pcm_bytes)?;
        f.flush()?;
        Some(TempFileGuard(pcm_path))
    } else {
        None
    };

    let meta_guard = if let Some(meta_val) = metadata {
        let ffmeta_text = crate::image_meta::format_ffmetadata(meta_val)?;
        let meta_path = tmp_dir.join(format!("{tag}.ffmeta"));
        fs::write(&meta_path, ffmeta_text)
            .with_context(|| format!("create temp ffmetadata file {}", meta_path.display()))?;
        Some(TempFileGuard(meta_path))
    } else {
        None
    };

    let bin = ffmpeg_bin();
    let codec = select_video_codec(&bin, &encode_opts.encoder);
    let mut cmd = Command::new(&bin);
    cmd.args([
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        &format!("{width}x{height}"),
        "-r",
        &source_fps.to_string(),
        "-i",
        "pipe:0",
    ]);
    let mut next_input_idx = 1usize;
    let audio_input_idx = if let Some(ref ag) = audio_guard {
        let idx = next_input_idx;
        next_input_idx += 1;
        cmd.args([
            "-f",
            "f32le",
            "-ar",
            &audio_sample_rate.to_string(),
            "-ac",
            &audio_channels.to_string(),
            "-i",
        ])
        .arg(&ag.0);
        Some(idx)
    } else {
        None
    };
    let meta_input_idx = if let Some(ref mg) = meta_guard {
        let idx = next_input_idx;
        cmd.args(["-f", "ffmetadata", "-i"]).arg(&mg.0);
        Some(idx)
    } else {
        None
    };

    cmd.args(["-map", "0:v"]);
    if let Some(aidx) = audio_input_idx {
        cmd.args(["-map", &format!("{aidx}:a")]);
    }
    if let Some(midx) = meta_input_idx {
        cmd.args(["-map_metadata", &midx.to_string()]);
    }

    let vf = if out_fps != source_fps {
        format!(
            "scale=in_range=full:out_range=limited:out_color_matrix=bt709,fps={out_fps},format=yuv420p"
        )
    } else {
        "scale=in_range=full:out_range=limited:out_color_matrix=bt709,format=yuv420p".to_string()
    };
    cmd.args(["-vf", &vf]);
    cmd.args(video_codec_args(codec, is_mp4));
    cmd.args(BT709_COLOR_TAGS);
    if out_fps != source_fps {
        cmd.args(["-r", &out_fps.to_string()]);
    }
    if !extra_tokens.is_empty() {
        cmd.args(&extra_tokens);
    }
    if has_audio {
        cmd.args(["-c:a", "aac", "-b:a", "192k", "-shortest"]);
    } else {
        cmd.arg("-an");
    }
    if is_mp4 {
        cmd.args(["-movflags", "+faststart+use_metadata_tags", "-f", "mp4"]);
    } else {
        cmd.args(["-f", "matroska"]);
    }
    cmd.arg(&out_path);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().with_context(|| {
        format!(
            "Failed to launch '{bin}' to encode {container_ext} video. Ensure ffmpeg is installed and on PATH (or set MDIT_FFMPEG_BIN)."
        )
    })?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(rgb_u8)
            .context("Failed writing raw RGB frames to ffmpeg stdin")?;
    }

    let output = child.wait_with_output()?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "ffmpeg {container_ext} encoding failed (exit {:?}): {}",
            output.status.code(),
            stderr.trim()
        );
    }

    let bytes = fs::read(&out_path)
        .with_context(|| format!("Failed to read encoded {container_ext} {}", out_path.display()))?;
    Ok(bytes)
}

/// Fallback poster frame extractor for `.mp4` files without a saved `.poster.jpg`.
pub fn extract_first_frame_dynamic(mp4_path: &Path) -> Result<image::DynamicImage> {
    let bin = ffmpeg_bin();
    let output = Command::new(&bin)
        .args(["-loglevel", "error", "-i"])
        .arg(mp4_path)
        .args([
            "-vframes",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .with_context(|| format!("Failed to invoke '{bin}' to extract video poster"))?;
    if !output.status.success() || output.stdout.is_empty() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(anyhow!(
            "ffmpeg poster extraction failed: {}",
            stderr.trim()
        ));
    }
    let img = image::load_from_memory(&output.stdout)?;
    Ok(img)
}

#[derive(Debug, Clone)]
pub struct StitchShotSpec {
    pub filename: String, // relative filename inside storyboard folder, e.g. "shot_01.mp4"
    pub duration_sec: f64,
    pub has_audio: bool,
}

#[derive(Debug, Clone)]
pub struct StitchOptions {
    pub transition: String, // "fade" | "cut"
    pub transition_sec: f64,
    pub audio_loudnorm: bool,
    pub fps: u32,
    pub video_encode: VideoEncodeOptions,
}

fn build_stitch_filter_complex(shots: &[StitchShotSpec], opts: &StitchOptions) -> (String, bool) {
    let n = shots.len();
    let all_have_audio = shots.iter().all(|s| s.has_audio);
    let min_dur = shots
        .iter()
        .map(|s| s.duration_sec)
        .fold(f64::INFINITY, f64::min);
    let use_fade = opts.transition != "cut" && opts.transition_sec > 0.01 && n >= 2 && min_dur > 0.2;
    let fade_d = if use_fade {
        opts.transition_sec.min(min_dur * 0.45).max(0.05)
    } else {
        0.0
    };

    let mut parts: Vec<String> = Vec::new();
    if use_fade {
        let mut cum_offset = 0.0f64;
        for i in 0..(n - 1) {
            cum_offset += shots[i].duration_sec - fade_d;
            let in_a = if i == 0 {
                "[0:v]".to_string()
            } else {
                format!("[v{i}]")
            };
            let in_b = format!("[{}:v]", i + 1);
            let out_lbl = if i + 1 == n - 1 {
                ",format=yuv420p[vout]".to_string()
            } else {
                format!("[v{}]", i + 1)
            };
            parts.push(format!(
                "{in_a}{in_b}xfade=transition=fade:duration={fade_d:.3}:offset={cum_offset:.3}{out_lbl}"
            ));
        }
        if all_have_audio {
            for i in 0..(n - 1) {
                let in_a = if i == 0 {
                    "[0:a]".to_string()
                } else {
                    format!("[a{i}]")
                };
                let in_b = format!("[{}:a]", i + 1);
                let out_lbl = if i + 1 == n - 1 {
                    if opts.audio_loudnorm {
                        ",loudnorm=I=-18:TP=-1.5:LRA=11[aout]".to_string()
                    } else {
                        "[aout]".to_string()
                    }
                } else {
                    format!("[a{}]", i + 1)
                };
                parts.push(format!("{in_a}{in_b}acrossfade=d={fade_d:.3}:c1=tri:c2=tri{out_lbl}"));
            }
        }
    } else {
        let mut v_inputs = String::new();
        for i in 0..n {
            v_inputs.push_str(&format!("[{i}:v]"));
        }
        parts.push(format!(
            "{v_inputs}concat=n={n}:v=1:a=0,format=yuv420p[vout]"
        ));
        if all_have_audio {
            let mut a_inputs = String::new();
            for i in 0..n {
                a_inputs.push_str(&format!("[{i}:a]"));
            }
            if opts.audio_loudnorm {
                parts.push(format!(
                    "{a_inputs}concat=n={n}:v=0:a=1,loudnorm=I=-18:TP=-1.5:LRA=11[aout]"
                ));
            } else {
                parts.push(format!("{a_inputs}concat=n={n}:v=0:a=1[aout]"));
            }
        }
    }

    (parts.join(";"), all_have_audio)
}

pub fn estimate_stitched_duration(shots: &[StitchShotSpec], opts: &StitchOptions) -> f64 {
    if shots.is_empty() {
        return 0.0;
    }
    let min_dur = shots
        .iter()
        .map(|s| s.duration_sec)
        .fold(f64::INFINITY, f64::min);
    let fade_d = if opts.transition != "cut" && opts.transition_sec > 0.01 && shots.len() >= 2 {
        opts.transition_sec.min(min_dur * 0.45).max(0.05)
    } else {
        0.0
    };
    let total_dur: f64 =
        shots.iter().map(|s| s.duration_sec).sum::<f64>() - fade_d * ((shots.len() - 1) as f64);
    total_dur.max(0.0)
}

/// Write reproducible `stitch.sh` and `stitch.ps1` scripts inside `folder`, then
/// stitch all `shots` into `folder/<output_name>` (e.g. `final.mp4` or `final.mkv`)
/// with optional standard container metadata (`-f ffmetadata`).
pub fn stitch_storyboard_folder(
    folder: &Path,
    shots: &[StitchShotSpec],
    output_name: &str,
    opts: &StitchOptions,
    metadata: Option<&serde_json::Value>,
) -> Result<(PathBuf, f64)> {
    if shots.is_empty() {
        bail!("Cannot stitch an empty storyboard");
    }

    let (filter_complex, has_audio) = build_stitch_filter_complex(shots, opts);
    let fps = opts.fps.max(1);
    let bin = ffmpeg_bin();
    let is_mp4 = opts.video_encode.is_mp4();
    let codec = select_video_codec(&bin, &opts.video_encode.encoder);
    let extra_tokens = parse_extra_ffmpeg_args(&opts.video_encode.extra_args)?;
    let codec_cli = video_codec_args(codec, is_mp4).join(" ");
    let color_cli = BT709_COLOR_TAGS.join(" ");
    let extra_bash = if extra_tokens.is_empty() {
        String::new()
    } else {
        format!(
            " {}",
            extra_tokens
                .iter()
                .map(|t| quote_bash_arg(t))
                .collect::<Vec<_>>()
                .join(" ")
        )
    };
    let extra_ps = if extra_tokens.is_empty() {
        String::new()
    } else {
        format!(
            " {}",
            extra_tokens
                .iter()
                .map(|t| quote_ps_arg(t))
                .collect::<Vec<_>>()
                .join(" ")
        )
    };
    let mux_cli = if is_mp4 {
        "-movflags +faststart"
    } else {
        "-f matroska"
    };

    // 1. Write portable Bash script (stitch.sh)
    let mut sh = String::from("#!/usr/bin/env bash\nset -euo pipefail\ncd \"$(dirname \"$0\")\"\n\nFFMPEG=\"${MDIT_FFMPEG_BIN:-ffmpeg}\"\n\"${FFMPEG}\" -y \\\n");
    for s in shots {
        sh.push_str(&format!("  -i \"{}\" \\\n", s.filename));
    }
    sh.push_str(&format!("  -filter_complex \"{}\" \\\n", filter_complex));
    sh.push_str("  -map \"[vout]\" \\\n");
    if has_audio {
        sh.push_str("  -map \"[aout]\" \\\n");
    }
    sh.push_str(&format!("  {codec_cli} {color_cli} -r {fps}{extra_bash} \\\n"));
    if has_audio {
        sh.push_str("  -c:a aac -ar 32000 -ac 2 -b:a 192k \\\n");
    } else {
        sh.push_str("  -an \\\n");
    }
    sh.push_str(&format!("  {mux_cli} \"{output_name}\"\n"));
    fs::write(folder.join("stitch.sh"), sh)?;

    // 2. Write Windows PowerShell script (stitch.ps1)
    let mut ps1 = String::from(
        "$ErrorActionPreference = 'Stop'\nPush-Location $PSScriptRoot\ntry {\n  $ffmpeg = if ($env:MDIT_FFMPEG_BIN) { $env:MDIT_FFMPEG_BIN } else { 'ffmpeg' }\n  & $ffmpeg -y `\n",
    );
    for s in shots {
        ps1.push_str(&format!("    -i '{}' `\n", s.filename));
    }
    ps1.push_str(&format!("    -filter_complex '{}' `\n", filter_complex));
    ps1.push_str("    -map '[vout]' `\n");
    if has_audio {
        ps1.push_str("    -map '[aout]' `\n");
    }
    ps1.push_str(&format!("    {codec_cli} {color_cli} -r {fps}{extra_ps} `\n"));
    if has_audio {
        ps1.push_str("    -c:a aac -ar 32000 -ac 2 -b:a 192k `\n");
    } else {
        ps1.push_str("    -an `\n");
    }
    ps1.push_str(&format!(
        "    {mux_cli} '{output_name}'\n  if ($LASTEXITCODE -ne 0) {{ throw \"ffmpeg exited with $LASTEXITCODE\" }}\n}} finally {{\n  Pop-Location\n}}\n"
    ));
    fs::write(folder.join("stitch.ps1"), ps1)?;

    // 3. Execute ffmpeg inside `folder`
    let meta_guard = if let Some(meta_val) = metadata {
        let ffmeta_text = crate::image_meta::format_ffmetadata(meta_val)?;
        let meta_path = std::env::temp_dir().join(format!(
            "mdit_stitch_{}_{:08x}.ffmeta",
            std::process::id(),
            rand::rng().next_u32()
        ));
        fs::write(&meta_path, ffmeta_text)
            .with_context(|| format!("create temp ffmetadata file {}", meta_path.display()))?;
        Some(TempFileGuard(meta_path))
    } else {
        None
    };

    let mut cmd = Command::new(&bin);
    cmd.current_dir(folder).args(["-y", "-loglevel", "error"]);
    for s in shots {
        cmd.arg("-i").arg(&s.filename);
    }
    if let Some(ref mg) = meta_guard {
        cmd.args(["-f", "ffmetadata", "-i"]).arg(&mg.0);
    }
    cmd.args(["-filter_complex", &filter_complex, "-map", "[vout]"]);
    if has_audio {
        cmd.args(["-map", "[aout]"]);
    }
    if meta_guard.is_some() {
        cmd.args(["-map_metadata", &shots.len().to_string()]);
    }
    cmd.args(video_codec_args(codec, is_mp4));
    cmd.args(BT709_COLOR_TAGS);
    cmd.args(["-r", &fps.to_string()]);
    if !extra_tokens.is_empty() {
        cmd.args(&extra_tokens);
    }
    if has_audio {
        cmd.args(["-c:a", "aac", "-ar", "32000", "-ac", "2", "-b:a", "192k"]);
    } else {
        cmd.arg("-an");
    }
    if is_mp4 {
        cmd.args(["-movflags", "+faststart+use_metadata_tags", "-f", "mp4"]);
    } else {
        cmd.args(["-f", "matroska"]);
    }
    cmd.arg(output_name);
    cmd.stdout(Stdio::null()).stderr(Stdio::piped());

    let output = cmd.output().with_context(|| {
        format!("Failed to invoke '{bin}' to stitch storyboard in {}", folder.display())
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        bail!(
            "ffmpeg storyboard stitch failed (exit {:?}): {}",
            output.status.code(),
            stderr.trim()
        );
    }

    let total_dur = estimate_stitched_duration(shots, opts);
    Ok((folder.join(output_name), total_dur))
}
