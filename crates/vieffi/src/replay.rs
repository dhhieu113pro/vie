use std::ffi::{c_char, CString};

use serde_json::Value;
use vie_core::replay::{replay_key, ReplayInput};

fn digest(value: &Value) -> Option<[u8; 32]> {
    let raw = value.as_str()?;
    if raw.len() != 64 || !raw.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    let mut digest = [0; 32];
    for (index, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&raw[index * 2..index * 2 + 2], 16).ok()?;
    }
    Some(digest)
}

fn key_from_json(json: &str) -> Option<String> {
    let value: Value = serde_json::from_str(json).ok()?;
    let language = match value.get("language") {
        Some(Value::Null) | None => None,
        Some(value) => Some(value.as_str()?),
    };
    let key = replay_key(ReplayInput {
        effective_text: value.get("text")?.as_str()?,
        engine_id: value.get("engine")?.as_str()?,
        model_revision: digest(value.get("model_revision")?)?,
        voice_id: value.get("voice")?.as_str()?,
        voice_revision: digest(value.get("voice_revision")?)?,
        recipe_revision: digest(value.get("recipe_revision")?)?,
        language,
        synthesis_speed: value.get("speed")?.as_f64()? as f32,
    })?;
    Some(key.to_string())
}

/// Compute the shared reader replay key without a reader handle or model load.
/// Accepts UTF-8 JSON; revision fields are hexadecimal SHA-256 digests.
/// Returns an owned string to be freed by `vieneu_free`, or NULL on invalid
/// input. The JSON is not retained.
///
/// # Safety
/// `request` must be NULL or a valid, NUL-terminated C string for the call.
#[no_mangle]
pub unsafe extern "C" fn vieneu_reader_replay_key_v1(request: *const c_char) -> *mut c_char {
    let result = super::isolated(|| {
        let json = super::take_utf8(request, "request")?;
        let key = key_from_json(json).ok_or("invalid replay input")?;
        CString::new(key).map_err(|error| error.to_string())
    });
    result
        .map(CString::into_raw)
        .unwrap_or(std::ptr::null_mut())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn replay_abi_matches_shared_vietnamese_fixture() {
        let value = serde_json::json!({
            "text": "Tiếng Việt 🎧",
            "engine": "vieneu-turbo",
            "voice": "fixture-voice",
            "model_revision": "01".repeat(32),
            "voice_revision": "02".repeat(32),
            "recipe_revision": "03".repeat(32),
            "language": "vi",
            "speed": 1.0,
        });
        let input = CString::new(value.to_string()).unwrap();
        let result = unsafe { vieneu_reader_replay_key_v1(input.as_ptr()) };
        assert!(!result.is_null());
        assert_eq!(
            unsafe { CStr::from_ptr(result) }.to_str().unwrap(),
            "v1-52b405201a786134a4e08a78ff9839dec3f3e20abe73f37649166635aaa768f9",
        );
        unsafe { super::super::vieneu_free(result) };
        assert!(unsafe { vieneu_reader_replay_key_v1(std::ptr::null()) }.is_null());
        let invalid = CString::new("{}").unwrap();
        assert!(unsafe { vieneu_reader_replay_key_v1(invalid.as_ptr()) }.is_null());
    }
}
