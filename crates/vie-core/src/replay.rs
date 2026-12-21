#![forbid(unsafe_code)]
//! Platform-neutral replay identity. Computing a key does not load an engine.

use sha2::{Digest, Sha256};

/// A caller-verified SHA-256 identity of an installed asset or synthesis recipe.
/// A caller that cannot identify a revision must skip persistent replay reuse.
pub type RevisionDigest = [u8; 32];

/// The actual inputs to synthesis, after any client-side text preprocessing.
/// Use canonical engine, voice, and language IDs agreed by the clients.
#[derive(Clone, Copy)]
pub struct ReplayInput<'a> {
    pub effective_text: &'a str,
    pub engine_id: &'a str,
    /// Identity of the actual resolved model pack, not its display name or path.
    pub model_revision: RevisionDigest,
    pub voice_id: &'a str,
    /// Identity of the preset assets or custom voice data actually loaded.
    pub voice_revision: RevisionDigest,
    /// Identity of the implementation and any options not represented below.
    /// Change this when synthesis, preprocessing, or output semantics change.
    pub recipe_revision: RevisionDigest,
    /// The resolved language; None represents automatic language selection.
    pub language: Option<&'a str>,
    /// Synthesis speed, not the player's playback rate.
    pub synthesis_speed: f32,
}

/// A local replay identity. It is not a History ID or an anonymized identifier.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ReplayKey([u8; 32]);

impl std::fmt::Display for ReplayKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("v1-")?;
        for byte in self.0 {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// Returns an opaque, versioned cache key, or None for invalid key inputs.
/// Does not normalize text, validate engine settings, access files, or cache audio.
pub fn replay_key(input: ReplayInput<'_>) -> Option<ReplayKey> {
    if input.effective_text.trim().is_empty()
        || input.engine_id.trim().is_empty()
        || input.voice_id.trim().is_empty()
        || input.language.is_some_and(|value| value.trim().is_empty())
        || !input.synthesis_speed.is_finite()
        || input.synthesis_speed <= 0.0
    {
        return None;
    }

    let mut hash = Sha256::new();
    // Keep the historical v1 domain tag: the crate move must not invalidate caches.
    hash.update(b"vie-shared:replay:v1\0");
    field(&mut hash, input.effective_text.as_bytes());
    field(&mut hash, input.engine_id.as_bytes());
    field(&mut hash, &input.model_revision);
    field(&mut hash, input.voice_id.as_bytes());
    field(&mut hash, &input.voice_revision);
    field(&mut hash, &input.recipe_revision);
    match input.language {
        Some(language) => {
            hash.update([1]);
            field(&mut hash, language.as_bytes());
        }
        None => hash.update([0]),
    }
    hash.update(input.synthesis_speed.to_le_bytes());
    Some(ReplayKey(hash.finalize().into()))
}

fn field(hash: &mut Sha256, bytes: &[u8]) {
    hash.update((bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> ReplayInput<'static> {
        ReplayInput {
            effective_text: "Tiếng Việt 🎧",
            engine_id: "vieneu-turbo",
            model_revision: [1; 32],
            voice_id: "fixture-voice",
            voice_revision: [2; 32],
            recipe_revision: [3; 32],
            language: Some("vi"),
            synthesis_speed: 1.0,
        }
    }

    #[test]
    fn stable_golden_key_for_vietnamese_and_emoji() {
        assert_eq!(
            replay_key(fixture()).unwrap().to_string(),
            "v1-52b405201a786134a4e08a78ff9839dec3f3e20abe73f37649166635aaa768f9"
        );
    }

    #[test]
    fn all_render_fields_change_the_key() {
        let base = fixture();
        for changed in [
            ReplayInput {
                effective_text: "Tiếng Việt",
                ..base
            },
            ReplayInput {
                engine_id: "kokoro",
                ..base
            },
            ReplayInput {
                model_revision: [4; 32],
                ..base
            },
            ReplayInput {
                voice_id: "other",
                ..base
            },
            ReplayInput {
                voice_revision: [4; 32],
                ..base
            },
            ReplayInput {
                recipe_revision: [4; 32],
                ..base
            },
            ReplayInput {
                language: Some("en"),
                ..base
            },
            ReplayInput {
                language: None,
                ..base
            },
            ReplayInput {
                synthesis_speed: 1.25,
                ..base
            },
        ] {
            assert_ne!(replay_key(base).unwrap(), replay_key(changed).unwrap());
        }
    }

    #[test]
    fn text_and_id_boundaries_do_not_alias() {
        let first = ReplayInput {
            effective_text: "a",
            engine_id: "bc",
            ..fixture()
        };
        let second = ReplayInput {
            effective_text: "ab",
            engine_id: "c",
            ..fixture()
        };
        assert_ne!(replay_key(first).unwrap(), replay_key(second).unwrap());
    }

    #[test]
    fn rejects_ambiguous_or_invalid_values() {
        for speed in [0.0, -0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(replay_key(ReplayInput {
                synthesis_speed: speed,
                ..fixture()
            })
            .is_none());
        }
        assert!(replay_key(ReplayInput {
            effective_text: " ",
            ..fixture()
        })
        .is_none());
        assert!(replay_key(ReplayInput {
            engine_id: "",
            ..fixture()
        })
        .is_none());
        assert!(replay_key(ReplayInput {
            voice_id: "",
            ..fixture()
        })
        .is_none());
        assert!(replay_key(ReplayInput {
            language: Some(""),
            ..fixture()
        })
        .is_none());
    }
}
