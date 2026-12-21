use super::{absolute, curl, Path, PathBuf, Result, Stage};
use std::{
    fs, io,
    sync::atomic::{AtomicUsize, Ordering},
    thread,
};

const HF: &str = "https://huggingface.co";
const MOSS: &str =
    "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX/resolve/ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae";
const TURBO: &str =
    "dhhieu114/vieneu-v3-turbo-enhanced/resolve/72c9a645ef18513ec5996f34ec0b3e03849da3e8";
const NANO: &str = "pnnbao-ump/VieNeu-TTS-v3-Nano/resolve/aba295eb96a6fa6003ebe417cc1f2802a7adc1dc";
const VOICES: &str =
    "pnnbao-ump/VieNeu-TTS-v3-Turbo/resolve/61b85e3d937fbbacb387714180e8182823512523";
const KOKORO: &str =
    "onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231";
const SUPERTONIC: &str =
    "supertone-oss-archive/supertonic-3/resolve/aafc6e32416a594460b32413efc49d7fe4ce6d46";
const MAX_MODEL_BYTES: u64 = 2 * 1024 * 1024 * 1024;

fn add(
    contributors: &mut Vec<(String, String)>,
    repo: &str,
    dest: &str,
    prefix: &str,
    names: &[&str],
) {
    contributors.extend(names.iter().map(|name| {
        (
            format!("{HF}/{repo}/{prefix}{name}"),
            format!("{dest}/{name}"),
        )
    }));
}

fn assets() -> Vec<(String, String)> {
    let mut items = vec![(
        "https://raw.githubusercontent.com/pnnbao97/sea-g2p/e825173f235d08ea19315b2b279fb11153b44cea/python/sea_g2p/sea_g2p.bin".into(),
        "sea_g2p.bin".into(),
    )];
    add(
        &mut items,
        MOSS,
        "moss_onnx",
        "",
        &[
            "moss_audio_tokenizer_decode_full.onnx",
            "moss_audio_tokenizer_decode_shared.data",
            "moss_audio_tokenizer_decode_step.onnx",
            "moss_audio_tokenizer_encode.onnx",
            "moss_audio_tokenizer_encode.data",
        ],
    );
    add(
        &mut items,
        TURBO,
        "vieneu_turbo",
        "onnx_update/",
        &[
            "config.json",
            "tokenizer.json",
            "vieneu_acoustic_cached.onnx",
            "vieneu_backbone_shared.data",
            "vieneu_decode_step.onnx",
            "vieneu_prefill.onnx",
            "vieneu_v3_heads.npz",
        ],
    );
    add(
        &mut items,
        TURBO,
        "vieneu_turbo",
        "",
        &["denoiser.onnx", "speaker_encoder.onnx"],
    );
    add(
        &mut items,
        NANO,
        "vieneu_nano",
        "",
        &[
            "config.json",
            "constants.npz",
            "codec_decoder.onnx",
            "codec_encoder.onnx",
            "denoiser.onnx",
            "duration_predictor.onnx",
            "reference_encoder.onnx",
            "speaker_encoder.onnx",
            "text_encoder.onnx",
            "vector_estimator.onnx",
        ],
    );
    add(
        &mut items,
        VOICES,
        "voices/ngoc_huyen",
        "gguf/voices/ngoc_huyen/",
        &["ref_codes.txt", "speaker.emb.txt"],
    );
    add(
        &mut items,
        KOKORO,
        "kokoro",
        "",
        &["onnx/model.onnx", "voices/af_heart.bin"],
    );
    add(
        &mut items,
        SUPERTONIC,
        "supertonic",
        "",
        &[
            "onnx/tts.json",
            "onnx/unicode_indexer.json",
            "onnx/duration_predictor.onnx",
            "onnx/text_encoder.onnx",
            "onnx/vector_estimator.onnx",
            "onnx/vocoder.onnx",
        ],
    );
    for voice in ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"] {
        add(
            &mut items,
            SUPERTONIC,
            "supertonic",
            "",
            &[&format!("voice_styles/{voice}.json")],
        );
    }
    items
}

pub fn list() -> Result<()> {
    println!("{}", serde_json::to_string_pretty(&assets())?);
    Ok(())
}

fn destination(root: &Path, name: &str) -> Result<PathBuf> {
    let parts = super::safe_parts(name)?;
    let mut current = root.to_path_buf();
    for part in parts.iter().take(parts.len() - 1) {
        current.push(part);
        match fs::create_dir(&current) {
            Ok(()) => {}
            Err(err)
                if err.kind() == io::ErrorKind::AlreadyExists
                    && fs::symlink_metadata(&current)?.file_type().is_dir() => {}
            Err(err) => return Err(err.into()),
        }
    }
    current.push(parts.last().ok_or("empty asset path")?);
    Ok(current)
}

fn fetch_one(root: &Path, url: &str, name: &str) -> Result<()> {
    let target = destination(root, name)?;
    match fs::symlink_metadata(&target) {
        Ok(meta) if !meta.is_file() => {
            return Err(format!("not a regular model file: {name}").into())
        }
        Ok(meta) if meta.len() > 0 => return Ok(()),
        Ok(_) => {}
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(err.into()),
    }
    let stage = Stage::new(target.parent().ok_or("model path has no parent")?)?;
    let partial = stage.0.join("download.part");
    println!("Downloading {name}");
    curl(url, &partial, MAX_MODEL_BYTES)?;
    fs::rename(partial, target)?;
    Ok(())
}

pub fn fetch(output: &Path) -> Result<()> {
    let output = absolute(output)?;
    fs::create_dir_all(&output)?;
    if !fs::symlink_metadata(&output)?.is_dir() {
        return Err("model output must be a directory, not a symlink".into());
    }
    let assets = assets();
    let next = AtomicUsize::new(0);
    thread::scope(|scope| -> Result<()> {
        let workers: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| -> Result<()> {
                    while let Some((url, name)) = assets.get(next.fetch_add(1, Ordering::Relaxed)) {
                        fetch_one(&output, url, name).map_err(|err| format!("{name}: {err}"))?;
                    }
                    Ok(())
                })
            })
            .collect();
        let mut result = Ok(());
        for worker in workers {
            if let Err(error) = worker.join().map_err(|_| "model fetch worker panicked")? {
                if result.is_ok() {
                    result = Err(error);
                }
            }
        }
        result
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pinned_assets_are_unique_and_complete() {
        let rows = assets();
        assert_eq!(rows.len(), 45);
        let targets: std::collections::HashSet<_> = rows.iter().map(|(_, name)| name).collect();
        assert_eq!(targets.len(), rows.len());
        assert!(targets
            .iter()
            .any(|name| name.as_str() == "supertonic/voice_styles/M5.json"));
        assert!(rows
            .iter()
            .all(|(url, path)| super::super::https(url).is_ok()
                && super::super::safe_parts(path).is_ok()));
    }

    #[cfg(unix)]
    #[test]
    fn refuses_symlink_subdirectory() -> Result<()> {
        let stage = Stage::new(&std::env::temp_dir())?;
        let root = stage.0.join("models");
        fs::create_dir(&root)?;
        std::os::unix::fs::symlink(&stage.0, root.join("evil"))?;
        assert!(destination(&root, "evil/model.onnx").is_err());
        Ok(())
    }
}
