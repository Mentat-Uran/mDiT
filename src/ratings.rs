use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const RATINGS_FILENAME: &str = "ratings.json";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageAnnotation {
    #[serde(default)]
    pub favorite: bool,
    #[serde(default)]
    pub rating: u8,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
struct StoredRatingEntry {
    #[serde(default)]
    favorite: bool,
    #[serde(default)]
    rating: u8,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    updated_ms: u64,
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn split_rel_name<'a>(output_dir: &Path, rel_name: &'a str) -> (PathBuf, &'a str) {
    if let Some((folder, leaf)) = rel_name.split_once('/') {
        (output_dir.join(folder), leaf)
    } else {
        (output_dir.to_path_buf(), rel_name)
    }
}

fn read_dir_ratings(dir: &Path) -> BTreeMap<String, StoredRatingEntry> {
    let path = dir.join(RATINGS_FILENAME);
    let Ok(text) = fs::read_to_string(&path) else {
        return BTreeMap::new();
    };
    serde_json::from_str::<BTreeMap<String, StoredRatingEntry>>(&text).unwrap_or_default()
}

fn write_dir_ratings(dir: &Path, map: &BTreeMap<String, StoredRatingEntry>) -> Result<()> {
    let path = dir.join(RATINGS_FILENAME);
    if map.is_empty() {
        if path.is_file() {
            let _ = fs::remove_file(&path);
        }
        return Ok(());
    }
    let json = serde_json::to_string_pretty(map)?;
    let tmp = dir.join(format!("{RATINGS_FILENAME}.tmp.{}", std::process::id()));
    fs::write(&tmp, json).with_context(|| format!("write {}", tmp.display()))?;
    if let Err(e) = fs::rename(&tmp, &path) {
        let _ = fs::remove_file(&tmp);
        return Err(e).with_context(|| format!("rename {} -> {}", tmp.display(), path.display()));
    }
    Ok(())
}

/// Load all per-folder `ratings.json` entries (plus optional root `ratings.json` for
/// legacy flat files) keyed by normalized relative filename (`<folder>/<leaf>` or `<leaf>`).
pub fn load_all(output_dir: &Path) -> HashMap<String, ImageAnnotation> {
    let mut out = HashMap::new();
    for (leaf, entry) in read_dir_ratings(output_dir) {
        if entry.favorite || entry.rating > 0 {
            out.insert(
                leaf,
                ImageAnnotation {
                    favorite: entry.favorite,
                    rating: entry.rating.clamp(0, 5),
                },
            );
        }
    }
    let Ok(rd) = fs::read_dir(output_dir) else {
        return out;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if !p.is_dir() {
            continue;
        }
        let Some(folder) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if folder.starts_with('.') {
            continue;
        }
        for (leaf, entry) in read_dir_ratings(&p) {
            if entry.favorite || entry.rating > 0 {
                out.insert(
                    format!("{folder}/{leaf}"),
                    ImageAnnotation {
                        favorite: entry.favorite,
                        rating: entry.rating.clamp(0, 5),
                    },
                );
            }
        }
    }
    out
}

pub fn update_one(
    output_dir: &Path,
    rel_name: &str,
    favorite: Option<bool>,
    rating: Option<u8>,
) -> Result<ImageAnnotation> {
    if let Some(r) = rating {
        if r > 5 {
            bail!("'rating' must be between 0 and 5.");
        }
    }
    let (dir, leaf) = split_rel_name(output_dir, rel_name);
    let mut map = read_dir_ratings(&dir);
    let prev = map.get(leaf).copied().unwrap_or_default();
    let next = ImageAnnotation {
        favorite: favorite.unwrap_or(prev.favorite),
        rating: rating.unwrap_or(prev.rating).clamp(0, 5),
    };
    if !next.favorite && next.rating == 0 {
        map.remove(leaf);
    } else {
        map.insert(
            leaf.to_string(),
            StoredRatingEntry {
                favorite: next.favorite,
                rating: next.rating,
                updated_ms: now_ms(),
            },
        );
    }
    write_dir_ratings(&dir, &map)?;
    Ok(next)
}

pub fn update_batch(
    output_dir: &Path,
    rel_names: &[String],
    favorite: Option<bool>,
    rating: Option<u8>,
) -> Result<usize> {
    if let Some(r) = rating {
        if r > 5 {
            bail!("'rating' must be between 0 and 5.");
        }
    }
    if rel_names.is_empty() {
        return Ok(0);
    }
    let mut grouped: HashMap<PathBuf, Vec<&str>> = HashMap::new();
    for rel in rel_names {
        let (dir, leaf) = split_rel_name(output_dir, rel);
        grouped.entry(dir).or_default().push(leaf);
    }
    let ts = now_ms();
    let mut count = 0usize;
    for (dir, leaves) in grouped {
        let mut map = read_dir_ratings(&dir);
        for leaf in leaves {
            let prev = map.get(leaf).copied().unwrap_or_default();
            let next = ImageAnnotation {
                favorite: favorite.unwrap_or(prev.favorite),
                rating: rating.unwrap_or(prev.rating).clamp(0, 5),
            };
            if !next.favorite && next.rating == 0 {
                map.remove(leaf);
            } else {
                map.insert(
                    leaf.to_string(),
                    StoredRatingEntry {
                        favorite: next.favorite,
                        rating: next.rating,
                        updated_ms: ts,
                    },
                );
            }
            count += 1;
        }
        write_dir_ratings(&dir, &map)?;
    }
    Ok(count)
}

pub fn remove_filenames(output_dir: &Path, rel_names: &[String]) -> Result<usize> {
    if rel_names.is_empty() {
        return Ok(0);
    }
    let mut grouped: HashMap<PathBuf, Vec<&str>> = HashMap::new();
    for rel in rel_names {
        let (dir, leaf) = split_rel_name(output_dir, rel);
        grouped.entry(dir).or_default().push(leaf);
    }
    let mut removed = 0usize;
    for (dir, leaves) in grouped {
        let mut map = read_dir_ratings(&dir);
        if map.is_empty() {
            continue;
        }
        let mut changed = false;
        for leaf in leaves {
            if map.remove(leaf).is_some() {
                removed += 1;
                changed = true;
            }
        }
        if changed {
            write_dir_ratings(&dir, &map)?;
        }
    }
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::RngCore;

    #[test]
    fn per_folder_ratings_json_persists_batches_and_cleans_empty_files() {
        let tmp = std::env::temp_dir()
            .join(format!("mdit_ratings_test_{:x}", rand::rng().next_u64()));
        let batch_dir = tmp.join("krea2_t2i_20261230_abcd");
        fs::create_dir_all(&batch_dir).unwrap();

        let ann = update_one(&tmp, "krea2_t2i_20261230_abcd/img_01_01.png", Some(true), Some(5))
            .unwrap();
        assert!(ann.favorite && ann.rating == 5);
        assert!(batch_dir.join(RATINGS_FILENAME).is_file());

        // Invalid rating > 5 rejected
        assert!(update_one(&tmp, "krea2_t2i_20261230_abcd/img_01_01.png", None, Some(6)).is_err());

        // Batch update preserves existing rating on img_01_01 and sets favorite on img_01_02
        let updated = update_batch(
            &tmp,
            &[
                "krea2_t2i_20261230_abcd/img_01_01.png".into(),
                "krea2_t2i_20261230_abcd/img_01_02.png".into(),
            ],
            Some(true),
            None,
        )
        .unwrap();
        assert_eq!(updated, 2);

        let all = load_all(&tmp);
        assert_eq!(
            all["krea2_t2i_20261230_abcd/img_01_01.png"],
            ImageAnnotation {
                favorite: true,
                rating: 5
            }
        );
        assert_eq!(
            all["krea2_t2i_20261230_abcd/img_01_02.png"],
            ImageAnnotation {
                favorite: true,
                rating: 0
            }
        );

        // Removing all entries deletes ratings.json cleanly
        let removed = remove_filenames(
            &tmp,
            &[
                "krea2_t2i_20261230_abcd/img_01_01.png".into(),
                "krea2_t2i_20261230_abcd/img_01_02.png".into(),
            ],
        )
        .unwrap();
        assert_eq!(removed, 2);
        assert!(!batch_dir.join(RATINGS_FILENAME).exists());

        let _ = fs::remove_dir_all(&tmp);
    }
}
