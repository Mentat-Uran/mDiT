use anyhow::{bail, Result};
use serde_json::Value;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const MDIT_KEYWORD: &str = "mdit";
const JPEG_COM_PREFIX: &[u8] = b"mdit:";
const MAX_EMBED_META_BYTES: usize = 4 * 1024 * 1024;
const MAX_CONTAINER_META_BOX_BYTES: u64 = 16 * 1024 * 1024;

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(chunk_type);
    hasher.update(data);
    out.extend_from_slice(&hasher.finalize().to_be_bytes());
}

fn build_png_itxt_data(keyword: &str, text: &str) -> Vec<u8> {
    // PNG iTXt: keyword \0 compression_flag(0) compression_method(0) language_tag \0 translated_keyword \0 utf8_text
    let mut data = Vec::with_capacity(keyword.len() + 5 + text.len());
    data.extend_from_slice(keyword.as_bytes());
    data.push(0); // null separator after keyword
    data.push(0); // uncompressed
    data.push(0); // compression method 0
    data.push(0); // empty language tag
    data.push(0); // empty translated keyword
    data.extend_from_slice(text.as_bytes());
    data
}

fn build_png_text_data(keyword: &str, text: &str) -> Vec<u8> {
    let mut data = Vec::with_capacity(keyword.len() + 1 + text.len());
    data.extend_from_slice(keyword.as_bytes());
    data.push(0);
    data.extend_from_slice(text.as_bytes());
    data
}

/// Inject UTF-8 JSON metadata into an encoded PNG right after the IHDR chunk
/// (matching ComfyUI's self-contained PNG text-chunk metadata convention).
pub fn inject_png_metadata(png_bytes: Vec<u8>, meta: &Value) -> Result<Vec<u8>> {
    if png_bytes.len() < 33 || &png_bytes[..8] != PNG_SIG {
        bail!("Invalid PNG buffer");
    }
    let ihdr_len = u32::from_be_bytes([png_bytes[8], png_bytes[9], png_bytes[10], png_bytes[11]]) as usize;
    if &png_bytes[12..16] != b"IHDR" {
        bail!("PNG missing leading IHDR chunk");
    }
    let insert_pos = 8 + 4 + 4 + ihdr_len + 4;
    if insert_pos > png_bytes.len() {
        bail!("Truncated PNG IHDR chunk");
    }

    let json_text = serde_json::to_string(meta)?;
    let itxt_data = build_png_itxt_data(MDIT_KEYWORD, &json_text);
    let sw_data = build_png_text_data("Software", "mdit");

    let mut out = Vec::with_capacity(png_bytes.len() + itxt_data.len() + sw_data.len() + 32);
    out.extend_from_slice(&png_bytes[..insert_pos]);
    write_png_chunk(&mut out, b"iTXt", &itxt_data);
    write_png_chunk(&mut out, b"tEXt", &sw_data);
    out.extend_from_slice(&png_bytes[insert_pos..]);
    Ok(out)
}

/// Inject UTF-8 JSON metadata into an encoded JPEG via a standard COM (0xFF 0xFE) segment.
pub fn inject_jpeg_metadata(jpeg_bytes: Vec<u8>, meta: &Value) -> Result<Vec<u8>> {
    if jpeg_bytes.len() < 4 || jpeg_bytes[0] != 0xFF || jpeg_bytes[1] != 0xD8 {
        bail!("Invalid JPEG buffer");
    }
    let json_bytes = serde_json::to_vec(meta)?;
    let seg_payload_len = JPEG_COM_PREFIX.len() + json_bytes.len();
    if seg_payload_len + 2 > 65535 {
        // JPEG COM segment max length is 65535 bytes; skip embedding if unusually huge.
        return Ok(jpeg_bytes);
    }

    let mut out = Vec::with_capacity(jpeg_bytes.len() + seg_payload_len + 4);
    out.extend_from_slice(&jpeg_bytes[..2]); // SOI
    out.push(0xFF);
    out.push(0xFE); // COM marker
    out.extend_from_slice(&((seg_payload_len + 2) as u16).to_be_bytes());
    out.extend_from_slice(JPEG_COM_PREFIX);
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&jpeg_bytes[2..]);
    Ok(out)
}

/// Serialize `meta` as an FFmpeg `ffmetadata` document (`-f ffmetadata -i <file> -map_metadata <idx>`)
/// storing the JSON payload under the standard `mdit` container tag (works for both MP4 and MKV
/// without CLI quoting or Windows command-line length limits).
pub fn format_ffmetadata(meta: &Value) -> Result<String> {
    let json_text = serde_json::to_string(meta)?;
    if json_text.len() > MAX_EMBED_META_BYTES {
        bail!(
            "Video embedded metadata exceeds {} bytes ({} bytes)",
            MAX_EMBED_META_BYTES,
            json_text.len()
        );
    }
    let mut out = String::with_capacity(json_text.len() + 32);
    out.push_str(";FFMETADATA1\nmdit=");
    for ch in json_text.chars() {
        match ch {
            '\\' | '=' | ';' | '#' | '\n' => {
                out.push('\\');
                out.push(ch);
            }
            '\r' => {}
            _ => out.push(ch),
        }
    }
    out.push('\n');
    Ok(out)
}

pub fn embed_metadata(img_bytes: Vec<u8>, format: &str, meta: &Value) -> Result<Vec<u8>> {
    match format {
        "png" => inject_png_metadata(img_bytes, meta),
        "jpeg" | "jpg" => inject_jpeg_metadata(img_bytes, meta),
        _ => Ok(img_bytes),
    }
}

fn parse_png_itxt(data: &[u8]) -> Option<(&str, &str)> {
    let kw_end = data.iter().position(|&b| b == 0)?;
    let keyword = std::str::from_utf8(&data[..kw_end]).ok()?;
    let rest = data.get(kw_end + 1..)?;
    if rest.len() < 2 {
        return None;
    }
    let comp_flag = rest[0];
    if comp_flag != 0 {
        return None;
    }
    let after_comp = &rest[2..];
    let lang_end = after_comp.iter().position(|&b| b == 0)?;
    let after_lang = after_comp.get(lang_end + 1..)?;
    let trans_end = after_lang.iter().position(|&b| b == 0)?;
    let text_bytes = after_lang.get(trans_end + 1..)?;
    let text = std::str::from_utf8(text_bytes).ok()?;
    Some((keyword, text))
}

fn parse_png_text(data: &[u8]) -> Option<(&str, &str)> {
    let kw_end = data.iter().position(|&b| b == 0)?;
    let keyword = std::str::from_utf8(&data[..kw_end]).ok()?;
    let text = std::str::from_utf8(data.get(kw_end + 1..)?).ok()?;
    Some((keyword, text))
}

/// Fast header-only scan of PNG chunks (stops at IDAT/IEND without reading pixel payload).
pub fn read_png_metadata(path: &Path) -> Option<Value> {
    let file = File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    let mut sig = [0u8; 8];
    reader.read_exact(&mut sig).ok()?;
    if &sig != PNG_SIG {
        return None;
    }

    let mut hdr = [0u8; 8];
    let mut crc = [0u8; 4];
    while reader.read_exact(&mut hdr).is_ok() {
        let len = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
        let ctype = &hdr[4..8];
        if ctype == b"IDAT" || ctype == b"IEND" {
            break;
        }
        if (ctype == b"iTXt" || ctype == b"tEXt") && len <= 4 * 1024 * 1024 {
            let mut data = vec![0u8; len];
            reader.read_exact(&mut data).ok()?;
            reader.read_exact(&mut crc).ok()?;
            let parsed = if ctype == b"iTXt" {
                parse_png_itxt(&data)
            } else {
                parse_png_text(&data)
            };
            if let Some((kw, txt)) = parsed {
                if kw == MDIT_KEYWORD {
                    if let Ok(val) = serde_json::from_str::<Value>(txt) {
                        return Some(val);
                    }
                }
            }
        } else {
            // Skip chunk body + CRC without loading into memory
            std::io::copy(&mut reader.by_ref().take((len as u64) + 4), &mut std::io::sink()).ok()?;
        }
    }
    None
}

/// Fast header-only scan of JPEG markers (stops at SOS 0xFF 0xDA).
pub fn read_jpeg_metadata(path: &Path) -> Option<Value> {
    let file = File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    let mut soi = [0u8; 2];
    reader.read_exact(&mut soi).ok()?;
    if soi != [0xFF, 0xD8] {
        return None;
    }

    let mut b = [0u8; 1];
    loop {
        // Find 0xFF marker prefix
        loop {
            if reader.read_exact(&mut b).is_err() {
                return None;
            }
            if b[0] == 0xFF {
                break;
            }
        }
        // Skip padding 0xFF bytes
        loop {
            if reader.read_exact(&mut b).is_err() {
                return None;
            }
            if b[0] != 0xFF {
                break;
            }
        }
        let marker = b[0];
        if marker == 0xDA || marker == 0xD9 {
            // SOS or EOI
            break;
        }
        if (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            continue;
        }
        let mut len_buf = [0u8; 2];
        reader.read_exact(&mut len_buf).ok()?;
        let seg_len = u16::from_be_bytes(len_buf) as usize;
        if seg_len < 2 {
            break;
        }
        let payload_len = seg_len - 2;
        if marker == 0xFE {
            let mut data = vec![0u8; payload_len];
            reader.read_exact(&mut data).ok()?;
            if let Some(json_slice) = data.strip_prefix(JPEG_COM_PREFIX) {
                if let Ok(val) = serde_json::from_slice::<Value>(json_slice) {
                    return Some(val);
                }
            }
        } else {
            std::io::copy(
                &mut reader.by_ref().take(payload_len as u64),
                &mut std::io::sink(),
            )
            .ok()?;
        }
    }
    None
}

fn iter_mp4_boxes(buf: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= buf.len() {
        let size32 = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
        let btype = [buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]];
        let (box_size, header_len) = if size32 == 0 {
            (buf.len() - pos, 8usize)
        } else if size32 == 1 {
            if pos + 16 > buf.len() {
                break;
            }
            let sz64 = u64::from_be_bytes([
                buf[pos + 8],
                buf[pos + 9],
                buf[pos + 10],
                buf[pos + 11],
                buf[pos + 12],
                buf[pos + 13],
                buf[pos + 14],
                buf[pos + 15],
            ]);
            if sz64 > usize::MAX as u64 {
                break;
            }
            (sz64 as usize, 16usize)
        } else if size32 >= 8 {
            (size32, 8usize)
        } else {
            break;
        };
        if box_size < header_len || pos.saturating_add(box_size) > buf.len() {
            break;
        }
        out.push((btype, &buf[pos + header_len..pos + box_size]));
        pos += box_size;
    }
    out
}

fn parse_mp4_meta_box(meta_payload: &[u8]) -> Option<Value> {
    // ISO/QuickTime `meta` is a FullBox (4-byte version+flags) followed by child boxes
    // (`hdlr`, `keys`, `ilst`), though some QuickTime writers omit the 4-byte header.
    let children = if meta_payload.len() >= 12 {
        let from4 = iter_mp4_boxes(&meta_payload[4..]);
        if from4.iter().any(|(t, _)| t == b"keys" || t == b"ilst") {
            from4
        } else {
            iter_mp4_boxes(meta_payload)
        }
    } else {
        return None;
    };

    let mut target_key_idx: Option<u32> = None;
    for (btype, payload) in &children {
        if btype == b"keys" && payload.len() >= 8 {
            // keys FullBox: 4-byte version+flags, 4-byte entry_count, then [size:u32, ns:4B, key_bytes...]
            let count = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
            let mut off = 8usize;
            for idx in 1..=count {
                if off + 8 > payload.len() {
                    break;
                }
                let esz = u32::from_be_bytes([
                    payload[off],
                    payload[off + 1],
                    payload[off + 2],
                    payload[off + 3],
                ]) as usize;
                if esz < 8 || off + esz > payload.len() {
                    break;
                }
                let key_bytes = &payload[off + 8..off + esz];
                if let Ok(k) = std::str::from_utf8(key_bytes) {
                    if k.eq_ignore_ascii_case(MDIT_KEYWORD) {
                        target_key_idx = Some(idx);
                        break;
                    }
                }
                off += esz;
            }
        }
    }

    let key_idx = target_key_idx?;
    let target_tag = key_idx.to_be_bytes();
    for (btype, payload) in &children {
        if btype == b"ilst" {
            for (item_type, item_payload) in iter_mp4_boxes(payload) {
                if item_type == target_tag {
                    for (sub_type, sub_payload) in iter_mp4_boxes(item_payload) {
                        // `data` box: 4-byte type indicator + 4-byte locale + UTF-8 value
                        if sub_type == *b"data" && sub_payload.len() > 8 {
                            if let Ok(val) = serde_json::from_slice::<Value>(&sub_payload[8..]) {
                                return Some(val);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

/// Fast seek-based scan of standard MP4 `moov/meta` (`keys`+`ilst`, written by FFmpeg
/// `-movflags +use_metadata_tags`) without reading `mdat` video payloads.
pub fn read_mp4_metadata(path: &Path) -> Option<Value> {
    let mut file = File::open(path).ok()?;
    let file_len = file.metadata().ok()?.len();
    if file_len < 12 {
        return None;
    }

    let mut pos = 0u64;
    let mut hdr = [0u8; 8];
    let mut ext_size = [0u8; 8];

    while pos + 8 <= file_len {
        file.seek(SeekFrom::Start(pos)).ok()?;
        file.read_exact(&mut hdr).ok()?;
        let size32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as u64;
        let box_type = &hdr[4..8];

        let (box_size, header_len) = if size32 == 0 {
            (file_len - pos, 8u64)
        } else if size32 == 1 {
            if pos + 16 > file_len {
                break;
            }
            file.read_exact(&mut ext_size).ok()?;
            (u64::from_be_bytes(ext_size), 16u64)
        } else if size32 >= 8 {
            (size32, 8u64)
        } else {
            break;
        };

        if box_size < header_len || pos.saturating_add(box_size) > file_len {
            break;
        }
        let payload_len = box_size - header_len;

        if box_type == b"moov" && payload_len <= MAX_CONTAINER_META_BOX_BYTES {
            let mut moov = vec![0u8; payload_len as usize];
            file.read_exact(&mut moov).ok()?;
            for (child_type, child_payload) in iter_mp4_boxes(&moov) {
                if child_type == *b"meta" {
                    if let Some(val) = parse_mp4_meta_box(child_payload) {
                        return Some(val);
                    }
                } else if child_type == *b"udta" {
                    for (u_type, u_payload) in iter_mp4_boxes(child_payload) {
                        if u_type == *b"meta" {
                            if let Some(val) = parse_mp4_meta_box(u_payload) {
                                return Some(val);
                            }
                        }
                    }
                }
            }
            return None;
        }

        pos = pos.saturating_add(box_size);
    }
    None
}

fn read_ebml_vint_slice(buf: &[u8], off: usize, mask_marker: bool) -> Option<(u64, usize)> {
    let b0 = *buf.get(off)?;
    if b0 == 0 {
        return None;
    }
    let width = b0.leading_zeros() as usize + 1;
    if width > 8 || off + width > buf.len() {
        return None;
    }
    let mut val = if mask_marker {
        (b0 & ((1u8 << (8 - width)) - 1)) as u64
    } else {
        b0 as u64
    };
    for i in 1..width {
        val = (val << 8) | (buf[off + i] as u64);
    }
    Some((val, width))
}

fn read_ebml_vint_file(file: &mut File, mask_marker: bool) -> Option<(u64, usize)> {
    let mut b0 = [0u8; 1];
    file.read_exact(&mut b0).ok()?;
    if b0[0] == 0 {
        return None;
    }
    let width = b0[0].leading_zeros() as usize + 1;
    if width > 8 {
        return None;
    }
    let mut val = if mask_marker {
        (b0[0] & ((1u8 << (8 - width)) - 1)) as u64
    } else {
        b0[0] as u64
    };
    if width > 1 {
        let mut rest = [0u8; 7];
        file.read_exact(&mut rest[..width - 1]).ok()?;
        for &b in &rest[..width - 1] {
            val = (val << 8) | (b as u64);
        }
    }
    Some((val, width))
}

fn parse_mkv_simple_tag(buf: &[u8]) -> Option<Value> {
    let mut off = 0usize;
    let mut tag_name: Option<&str> = None;
    let mut tag_string: Option<&str> = None;
    while off < buf.len() {
        let (id, id_w) = read_ebml_vint_slice(buf, off, false)?;
        let (sz, sz_w) = read_ebml_vint_slice(buf, off + id_w, true)?;
        let start = off + id_w + sz_w;
        let end = start.checked_add(sz as usize)?;
        if end > buf.len() {
            break;
        }
        let payload = &buf[start..end];
        match id {
            0x45A3 => tag_name = std::str::from_utf8(payload).ok(),
            0x4487 => tag_string = std::str::from_utf8(payload).ok(),
            _ => {}
        }
        off = end;
    }
    if tag_name?.eq_ignore_ascii_case(MDIT_KEYWORD) {
        serde_json::from_str::<Value>(tag_string?).ok()
    } else {
        None
    }
}

fn parse_mkv_tags_payload(buf: &[u8]) -> Option<Value> {
    let mut off = 0usize;
    while off < buf.len() {
        let (id, id_w) = read_ebml_vint_slice(buf, off, false)?;
        let (sz, sz_w) = read_ebml_vint_slice(buf, off + id_w, true)?;
        let start = off + id_w + sz_w;
        let end = start.checked_add(sz as usize)?;
        if end > buf.len() {
            break;
        }
        let payload = &buf[start..end];
        if id == 0x7373 {
            // Tag -> inspect SimpleTag (0x67C8) children
            let mut toff = 0usize;
            while toff < payload.len() {
                let (sid, sid_w) = read_ebml_vint_slice(payload, toff, false)?;
                let (ssz, ssz_w) = read_ebml_vint_slice(payload, toff + sid_w, true)?;
                let sstart = toff + sid_w + ssz_w;
                let send = sstart.checked_add(ssz as usize)?;
                if send > payload.len() {
                    break;
                }
                if sid == 0x67C8 {
                    if let Some(val) = parse_mkv_simple_tag(&payload[sstart..send]) {
                        return Some(val);
                    }
                }
                toff = send;
            }
        }
        off = end;
    }
    None
}

/// Fast seek-based scan of standard Matroska `Segment/Tags/Tag/SimpleTag` (`MDIT`,
/// written by FFmpeg `-f ffmetadata`) skipping `Cluster` video payloads via `seek`.
pub fn read_mkv_metadata(path: &Path) -> Option<Value> {
    let mut file = File::open(path).ok()?;
    let file_len = file.metadata().ok()?.len();
    if file_len < 16 {
        return None;
    }

    // 1. EBML header (0x1A45DFA3)
    let (ebml_id, ebml_id_w) = read_ebml_vint_file(&mut file, false)?;
    if ebml_id != 0x1A45DFA3 {
        return None;
    }
    let (ebml_sz, ebml_sz_w) = read_ebml_vint_file(&mut file, true)?;
    let seg_pos = (ebml_id_w as u64) + (ebml_sz_w as u64) + ebml_sz;
    if seg_pos >= file_len {
        return None;
    }

    // 2. Segment (0x18538067)
    file.seek(SeekFrom::Start(seg_pos)).ok()?;
    let (seg_id, seg_id_w) = read_ebml_vint_file(&mut file, false)?;
    if seg_id != 0x18538067 {
        return None;
    }
    let (seg_sz, seg_sz_w) = read_ebml_vint_file(&mut file, true)?;
    let unknown_seg = seg_sz == ((1u64 << (7 * seg_sz_w)) - 1);
    let seg_start = seg_pos + (seg_id_w as u64) + (seg_sz_w as u64);
    let seg_end = if unknown_seg {
        file_len
    } else {
        seg_start.saturating_add(seg_sz).min(file_len)
    };

    // 3. Walk top-level Segment children via Seek, skipping Clusters without reading payload
    let mut pos = seg_start;
    while pos + 2 < seg_end {
        file.seek(SeekFrom::Start(pos)).ok()?;
        let (elem_id, id_w) = read_ebml_vint_file(&mut file, false)?;
        let (elem_sz, sz_w) = read_ebml_vint_file(&mut file, true)?;
        let unknown_elem = elem_sz == ((1u64 << (7 * sz_w)) - 1);
        let payload_start = pos + (id_w as u64) + (sz_w as u64);
        if unknown_elem || payload_start > seg_end {
            break;
        }
        let next_pos = payload_start.saturating_add(elem_sz);
        if next_pos > seg_end {
            break;
        }
        if elem_id == 0x1254C367 && elem_sz <= MAX_CONTAINER_META_BOX_BYTES {
            let mut buf = vec![0u8; elem_sz as usize];
            file.read_exact(&mut buf).ok()?;
            if let Some(val) = parse_mkv_tags_payload(&buf) {
                return Some(val);
            }
        }
        pos = next_pos;
    }
    None
}

/// Read embedded `mdit` metadata from a PNG, JPEG, MP4, or MKV file without decoding media payloads.
pub fn read_embedded_metadata(path: &Path) -> Option<Value> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "png" => read_png_metadata(path),
        "jpg" | "jpeg" => read_jpeg_metadata(path),
        "mp4" => read_mp4_metadata(path),
        "mkv" => read_mkv_metadata(path),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::codecs::jpeg::JpegEncoder;
    use image::codecs::png::PngEncoder;
    use image::{ExtendedColorType, ImageEncoder};
    use serde_json::json;

    #[test]
    fn png_and_jpeg_metadata_roundtrip_with_unicode() {
        let rgb = vec![120u8; 16 * 16 * 3];
        let meta = json!({
            "recipe": "krea2/t2i",
            "residency": "dit_resident",
            "models": { "dit": "diffusion_models/krea2_turbo_nvfp4.safetensors" },
            "params": { "prompt": "夕阳下的高山天文台 · Zelda 4K", "width": 3840, "height": 2160, "steps": 8, "seed": 42 }
        });

        let mut png_raw = Vec::new();
        PngEncoder::new(&mut png_raw)
            .write_image(&rgb, 16, 16, ExtendedColorType::Rgb8)
            .unwrap();
        let png_with_meta = embed_metadata(png_raw, "png", &meta).unwrap();
        // Verify image still decodes cleanly
        let decoded = image::load_from_memory(&png_with_meta).unwrap();
        assert_eq!(decoded.width(), 16);
        let tmp_png = std::env::temp_dir().join("mdit_meta_test.png");
        std::fs::write(&tmp_png, &png_with_meta).unwrap();
        let extracted_png = read_embedded_metadata(&tmp_png).unwrap();
        let _ = std::fs::remove_file(&tmp_png);
        assert_eq!(extracted_png, meta);

        let mut jpg_raw = Vec::new();
        JpegEncoder::new(&mut jpg_raw)
            .write_image(&rgb, 16, 16, ExtendedColorType::Rgb8)
            .unwrap();
        let jpg_with_meta = embed_metadata(jpg_raw, "jpeg", &meta).unwrap();
        let decoded_jpg = image::load_from_memory(&jpg_with_meta).unwrap();
        assert_eq!(decoded_jpg.width(), 16);
        let tmp_jpg = std::env::temp_dir().join("mdit_meta_test.jpg");
        std::fs::write(&tmp_jpg, &jpg_with_meta).unwrap();
        let extracted_jpg = read_embedded_metadata(&tmp_jpg).unwrap();
        let _ = std::fs::remove_file(&tmp_jpg);
        assert_eq!(extracted_jpg, meta);
    }

    #[test]
    fn handles_missing_and_invalid_buffers() {
        let meta = json!({"recipe": "krea2/t2i"});
        assert!(inject_png_metadata(vec![0, 1, 2], &meta).is_err());
        assert!(inject_jpeg_metadata(vec![0, 1, 2], &meta).is_err());

        // Unsupported format returns bytes unchanged
        let raw = vec![1u8, 2, 3, 4];
        assert_eq!(embed_metadata(raw.clone(), "webp", &meta).unwrap(), raw);

        // Plain PNG without embedded metadata returns None
        let rgb = vec![42u8; 8 * 8 * 3];
        let mut png_raw = Vec::new();
        PngEncoder::new(&mut png_raw)
            .write_image(&rgb, 8, 8, ExtendedColorType::Rgb8)
            .unwrap();
        let tmp_plain = std::env::temp_dir().join("mdit_plain_nometa.png");
        std::fs::write(&tmp_plain, &png_raw).unwrap();
        assert!(read_embedded_metadata(&tmp_plain).is_none());
        let _ = std::fs::remove_file(&tmp_plain);
    }

    #[test]
    fn mp4_and_mkv_standard_ffmetadata_roundtrip() {
        let meta = json!({
            "recipe": "minimax_h3/t2v",
            "width": 1280,
            "height": 720,
            "duration_sec": 5.2,
            "params": { "prompt": "春日博丽神社 · 樱花飘落\n第二行 #tag; k=v\\end", "seed": 20422 }
        });

        let ffmeta = format_ffmetadata(&meta).unwrap();
        assert!(ffmeta.starts_with(";FFMETADATA1\nmdit="));

        // Real ffmpeg roundtrip for both MP4 (-movflags +faststart+use_metadata_tags) and MKV
        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let meta_path = tmp_dir.join(format!("mdit_test_{pid}.ffmeta"));
        std::fs::write(&meta_path, &ffmeta).unwrap();

        let ffmpeg = std::env::var("MDIT_FFMPEG_BIN")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "ffmpeg".to_string());

        for (ext, fmt, extra) in [
            ("mp4", "mp4", vec!["-movflags", "+faststart+use_metadata_tags"]),
            ("mkv", "matroska", vec![]),
        ] {
            let out_path = tmp_dir.join(format!("mdit_meta_rt_{pid}.{ext}"));
            let status = std::process::Command::new(&ffmpeg)
                .args([
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=64x64:d=0.1:r=24",
                    "-f",
                    "ffmetadata",
                    "-i",
                ])
                .arg(&meta_path)
                .args(["-map", "0:v", "-map_metadata", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p"])
                .args(&extra)
                .args(["-f", fmt])
                .arg(&out_path)
                .status();

            if let Ok(st) = status {
                if st.success() {
                    let parsed = read_embedded_metadata(&out_path)
                        .unwrap_or_else(|| panic!("failed reading {ext} metadata"));
                    assert_eq!(parsed, meta, "roundtrip mismatch for {ext}");
                }
            }
            let _ = std::fs::remove_file(&out_path);
        }
        let _ = std::fs::remove_file(&meta_path);
    }
}
