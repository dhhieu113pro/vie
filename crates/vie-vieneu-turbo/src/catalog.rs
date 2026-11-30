//! Curated preset-voice metadata (Python `voices_v3_turbo.json`).
//!
//! Python keys presets by friendly Vietnamese name and resolves old names
//! through `aliases` ("Minh Quân Pro" → "Hải Đăng"); the Rust on-device voice
//! pack directories are slugs of those names/aliases. This table mirrors the
//! *catalog side* (label/gender/description/featured + the default voice) so
//! `/api/voices` can present the same metadata as the Python release without
//! touching the synthesis data, which already lives in the pack directories.

use serde_json::Value;
use std::sync::OnceLock;

pub const VOICE_METADATA: &str = ".vieneu-http.json";

/// Embedded catalog, generated from the Python release's
/// `src/vieneu/assets/voices_v3_turbo.json` (23/6 curation 09/2026); dirs on
/// the device use slugs of presets or aliases, so both slug shapes appear here.
static CATALOG_JSON: &str = include_str!("catalog.json");

fn catalog() -> &'static Value {
    static PARSED: OnceLock<Value> = OnceLock::new();
    PARSED.get_or_init(|| {
        serde_json::from_str(CATALOG_JSON)
            .expect("embedded catalog.json must parse")
    })
}

/// Catalog metadata for a voice-pack directory slug, if that slug is a known
/// preset or alias. User clones (own slugs) correctly fall through to `None`.
pub fn lookup(slug: &str) -> Option<Value> {
    catalog()
        .get("presets")
        .and_then(|presets| presets.get(slug))
        .cloned()
}

/// Friendly display name ("Hải Đăng") or the id itself for unknown voices.
pub fn label(slug: &str, voice_dir: &std::path::Path) -> String {
    if let Some(entry) = lookup(slug) {
        return entry
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or(slug)
            .to_owned();
    }
    // User clones carry their own sidecar label.
    std::fs::read(voice_dir.join(VOICE_METADATA))
        .ok()
        .and_then(|raw| serde_json::from_slice::<Value>(&raw).ok())
        .and_then(|value| {
            value
                .get("label")
                .and_then(Value::as_str)
                .filter(|v| !v.is_empty())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| slug.to_owned())
}

/// The catalog's default voice slug ("hai_dang" for the Turbo curation).
pub fn default_voice_slug() -> &'static str {
    catalog()
        .get("default_voice_slug")
        .and_then(Value::as_str)
        .unwrap_or("")
}

/// Catalog slugs for a *display name* ("Hải Đăng" → ["hai_dang",
/// "minh_quan", "minh_quan_pro"]): the voices API hands the front its
/// friendly default, and a page roundtrips it verbatim into `voice:` fields.
/// Several slugs can carry the same name — the caller picks the one whose
/// pack exists on this device.
pub fn slugs_of_name(name: &str) -> Vec<String> {
    if name.trim().is_empty() {
        return Vec::new();
    }
    catalog()
        .get("presets")
        .and_then(Value::as_object)
        .map(|presets| {
            presets
                .iter()
                .filter(|(_, entry)| {
                    entry.get("name").and_then(Value::as_str) == Some(name)
                        || entry
                            .get("aliases")
                            .and_then(Value::as_array)
                            .map(|a| a.iter().any(|a| a.as_str() == Some(name)))
                            .unwrap_or(false)
                })
                .map(|(slug, _)| slug.clone())
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alias_slugs_resolve_to_friendly_names() {
        assert_eq!(lookup("minh_quan_pro").unwrap()["name"], "Hải Đăng");
        assert_eq!(lookup("anh_khoi").unwrap()["name"], "Thiện Minh");
        assert_eq!(lookup("adam_bua").unwrap()["name"], "Adam bựa");
        assert_eq!(lookup("adam_bua").unwrap()["gender"], "male");
        assert_eq!(
            lookup("truc_ly").unwrap()["description"],
            "Nữ · Bắc · Phong cách tự nhiên"
        );
        assert_eq!(lookup("truc_ly").unwrap()["featured"], 2);
        // Every on-device built-in must present gender + a friendly label.
        let builtins = [
            "adam_bua", "anh_khoi", "cli-battery-01", "cli-battery-05",
            "cli-ffi-battery-01", "mai_anh", "minh_quan_pro", "ngoc_huyen",
            "ngoc_tran", "quang_son", "thien_tam_duc", "thuy_dung", "truc_ly",
        ];
        let covered = builtins
            .iter()
            .filter(|id| lookup(id).is_some())
            .count();
        assert_eq!(covered, builtins.len() - 3, "all presets covered; the 3 battery voices none");
        assert!(lookup("cli-battery-01").is_none());
    }

    #[test]
    fn default_voice_is_hai_dang() {
        assert_eq!(default_voice_slug(), "hai_dang");
    }

    #[test]
    fn display_names_resolve_to_pack_slugs() {
        // the roster default is a display name shared by several slugs; the
        // on-device pack (minh_quan_pro) must be among the candidates
        let slugs = slugs_of_name("Hải Đăng");
        assert!(slugs.contains(&"minh_quan_pro".to_owned()), "{slugs:?}");
        assert!(slugs.contains(&"hai_dang".to_owned()), "{slugs:?}");
        assert!(slugs_of_name("").is_empty());
        assert!(slugs_of_name("not-a-catalog-voice").is_empty());
    }
}
