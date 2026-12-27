use anyhow::{bail, Context, Result};
use rusqlite::{params, Connection};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub const GALLERY_DB_FILENAME: &str = "rating.sqlite3";

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct ImageAnnotation {
    pub favorite: bool,
    pub rating: u8,
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// SQLite-backed store (`<output_dir>/rating.sqlite3`) persisting per-image
/// favorites and 0..=5 star ratings across restarts and clients.
pub struct GalleryDb {
    conn: Connection,
}

impl GalleryDb {
    pub fn open(output_dir: &Path) -> Result<Self> {
        let db_path = output_dir.join(GALLERY_DB_FILENAME);
        let conn = Connection::open(&db_path)
            .with_context(|| format!("open gallery database {}", db_path.display()))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA busy_timeout = 5000;
             CREATE TABLE IF NOT EXISTS image_annotations (
                 filename   TEXT PRIMARY KEY,
                 favorite   INTEGER NOT NULL DEFAULT 0,
                 rating     INTEGER NOT NULL DEFAULT 0 CHECK (rating >= 0 AND rating <= 5),
                 updated_ms INTEGER NOT NULL
             );",
        )
        .context("initialize gallery database schema")?;
        Ok(Self { conn })
    }

    /// Delete any rows whose image files no longer exist in `output_dir`.
    /// Invoked on server startup to keep `rating.sqlite3` strictly in sync.
    pub fn prune_missing(&mut self, existing_filenames: &HashSet<String>) -> Result<usize> {
        let stored: Vec<String> = {
            let mut stmt = self
                .conn
                .prepare("SELECT filename FROM image_annotations")?;
            let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
            rows.filter_map(|r| r.ok()).collect()
        };
        let stale: Vec<String> = stored
            .into_iter()
            .filter(|name| !existing_filenames.contains(name))
            .collect();
        if stale.is_empty() {
            return Ok(0);
        }
        self.remove_filenames(&stale)
    }

    pub fn load_all(&self) -> Result<HashMap<String, ImageAnnotation>> {
        let mut stmt = self
            .conn
            .prepare("SELECT filename, favorite, rating FROM image_annotations")?;
        let mut map = HashMap::new();
        let rows = stmt.query_map([], |r| {
            let name: String = r.get(0)?;
            let fav: i64 = r.get(1)?;
            let rating: i64 = r.get(2)?;
            Ok((
                name,
                ImageAnnotation {
                    favorite: fav != 0,
                    rating: rating.clamp(0, 5) as u8,
                },
            ))
        })?;
        for row in rows {
            let (name, ann) = row?;
            map.insert(name, ann);
        }
        Ok(map)
    }

    pub fn get(&self, filename: &str) -> Result<ImageAnnotation> {
        let mut stmt = self.conn.prepare(
            "SELECT favorite, rating FROM image_annotations WHERE filename = ?1",
        )?;
        let mut rows = stmt.query(params![filename])?;
        if let Some(row) = rows.next()? {
            let fav: i64 = row.get(0)?;
            let rating: i64 = row.get(1)?;
            Ok(ImageAnnotation {
                favorite: fav != 0,
                rating: rating.clamp(0, 5) as u8,
            })
        } else {
            Ok(ImageAnnotation::default())
        }
    }

    pub fn update_one(
        &mut self,
        filename: &str,
        favorite: Option<bool>,
        rating: Option<u8>,
    ) -> Result<ImageAnnotation> {
        if let Some(r) = rating {
            if r > 5 {
                bail!("'rating' must be between 0 and 5.");
            }
        }
        let prev = self.get(filename)?;
        let next = ImageAnnotation {
            favorite: favorite.unwrap_or(prev.favorite),
            rating: rating.unwrap_or(prev.rating),
        };
        if !next.favorite && next.rating == 0 {
            self.conn.execute(
                "DELETE FROM image_annotations WHERE filename = ?1",
                params![filename],
            )?;
        } else {
            self.conn.execute(
                "INSERT INTO image_annotations (filename, favorite, rating, updated_ms)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(filename) DO UPDATE SET
                     favorite = excluded.favorite,
                     rating = excluded.rating,
                     updated_ms = excluded.updated_ms",
                params![filename, i64::from(next.favorite), i64::from(next.rating), now_ms()],
            )?;
        }
        Ok(next)
    }

    pub fn update_batch(
        &mut self,
        filenames: &[String],
        favorite: Option<bool>,
        rating: Option<u8>,
    ) -> Result<usize> {
        if let Some(r) = rating {
            if r > 5 {
                bail!("'rating' must be between 0 and 5.");
            }
        }
        if filenames.is_empty() {
            return Ok(0);
        }
        let ts = now_ms();
        let tx = self.conn.transaction()?;
        let mut count = 0usize;
        for name in filenames {
            let prev = {
                let mut stmt = tx.prepare_cached(
                    "SELECT favorite, rating FROM image_annotations WHERE filename = ?1",
                )?;
                let mut rows = stmt.query(params![name])?;
                if let Some(row) = rows.next()? {
                    ImageAnnotation {
                        favorite: row.get::<_, i64>(0)? != 0,
                        rating: row.get::<_, i64>(1)?.clamp(0, 5) as u8,
                    }
                } else {
                    ImageAnnotation::default()
                }
            };
            let next = ImageAnnotation {
                favorite: favorite.unwrap_or(prev.favorite),
                rating: rating.unwrap_or(prev.rating),
            };
            if !next.favorite && next.rating == 0 {
                tx.execute(
                    "DELETE FROM image_annotations WHERE filename = ?1",
                    params![name],
                )?;
            } else {
                tx.execute(
                    "INSERT INTO image_annotations (filename, favorite, rating, updated_ms)
                     VALUES (?1, ?2, ?3, ?4)
                     ON CONFLICT(filename) DO UPDATE SET
                         favorite = excluded.favorite,
                         rating = excluded.rating,
                         updated_ms = excluded.updated_ms",
                    params![name, i64::from(next.favorite), i64::from(next.rating), ts],
                )?;
            }
            count += 1;
        }
        tx.commit()?;
        Ok(count)
    }

    pub fn remove_filenames(&mut self, filenames: &[String]) -> Result<usize> {
        if filenames.is_empty() {
            return Ok(0);
        }
        let tx = self.conn.transaction()?;
        let mut removed = 0usize;
        {
            let mut stmt =
                tx.prepare_cached("DELETE FROM image_annotations WHERE filename = ?1")?;
            for name in filenames {
                removed += stmt.execute(params![name])?;
            }
        }
        tx.commit()?;
        Ok(removed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::RngCore;
    use std::fs;

    #[test]
    fn gallery_db_persists_prunes_and_updates_in_batch() {
        let tmp = std::env::temp_dir()
            .join(format!("mdit_gallery_db_test_{:x}", rand::rng().next_u64()));
        fs::create_dir_all(&tmp).unwrap();

        {
            let mut db = GalleryDb::open(&tmp).expect("open db");
            let ann = db.update_one("a.png", Some(true), Some(5)).unwrap();
            assert!(ann.favorite && ann.rating == 5);
            db.update_one("b.png", Some(false), Some(3)).unwrap();
            db.update_one("stale.png", Some(true), Some(4)).unwrap();

            // Invalid rating > 5 rejected
            assert!(db.update_one("a.png", None, Some(6)).is_err());

            // Batch favorite update preserves existing rating
            let updated = db
                .update_batch(&["b.png".into(), "c.png".into()], Some(true), None)
                .unwrap();
            assert_eq!(updated, 2);
            assert_eq!(
                db.get("b.png").unwrap(),
                ImageAnnotation {
                    favorite: true,
                    rating: 3
                }
            );
            assert_eq!(
                db.get("c.png").unwrap(),
                ImageAnnotation {
                    favorite: true,
                    rating: 0
                }
            );

            // Clearing both favorite and rating removes the row cleanly
            db.update_one("c.png", Some(false), Some(0)).unwrap();
            assert!(!db.load_all().unwrap().contains_key("c.png"));
        }

        // Reopen & prune stale entries on startup
        {
            let mut db = GalleryDb::open(&tmp).expect("reopen db");
            let existing: HashSet<String> = ["a.png".to_string(), "b.png".to_string()]
                .into_iter()
                .collect();
            let pruned = db.prune_missing(&existing).unwrap();
            assert_eq!(pruned, 1);

            let all = db.load_all().unwrap();
            assert_eq!(all.len(), 2);
            assert_eq!(all["a.png"].rating, 5);
            assert!(all["b.png"].favorite);

            let removed = db.remove_filenames(&["a.png".into()]).unwrap();
            assert_eq!(removed, 1);
            assert!(!db.load_all().unwrap().contains_key("a.png"));
        }

        let _ = fs::remove_dir_all(&tmp);
    }
}
