use std::fs;
use std::path::PathBuf;

use vieneu_supertonic::assets::{load_config, load_indexer, load_styles};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("supertonic-assets-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("onnx")).unwrap();
    fs::create_dir_all(dir.join("voice_styles")).unwrap();
    dir
}

#[test]
fn loads_config_indexer_and_styles() {
    let dir = temp_dir("ok");
    fs::write(dir.join("onnx/tts.json"), r#"{"ae":{"sample_rate":44100,"base_chunk_size":16},"ttl":{"chunk_compress_factor":2,"latent_dim":64}}"#).unwrap();
    fs::write(dir.join("onnx/unicode_indexer.json"), "[0,1,-1]").unwrap();
    let style = r#"{"style_ttl":{"dims":[1,2,3],"data":[0.0,1.0,2.0,3.0,4.0,5.0]},"style_dp":{"dims":[1,2,3],"data":[0.5,0.5,0.5,0.5,0.5,0.5]}}"#;
    for voice in ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"] {
        fs::write(dir.join("voice_styles").join(format!("{voice}.json")), style).unwrap();
    }

    let cfg = load_config(&dir).unwrap();
    assert_eq!(cfg.sample_rate, 44100);
    assert_eq!(cfg.base_chunk, 16);
    assert_eq!(cfg.compress, 2);
    assert_eq!(cfg.latent_dim, 64);
    assert_eq!(load_indexer(&dir).unwrap(), vec![0, 1, -1]);
    let styles = load_styles(&dir).unwrap();
    assert_eq!(styles["F1"].ttl_dims, [1, 2, 3]);
    assert_eq!(styles["F1"].ttl.len(), 6);

    fs::write(dir.join("voice_styles/F1.json"), r#"{"style_ttl":{"dims":[1,2],"data":[]},"style_dp":{"dims":[1,2,3],"data":[]}}"#).unwrap();
    assert!(load_styles(&dir).is_err());
    fs::write(dir.join("voice_styles/F1.json"), format!(r#"{{"style_ttl":{{"dims":[1,2,{}],"data":[]}},"style_dp":{{"dims":[1,2,3],"data":[]}}}}"#, usize::MAX)).unwrap();
    assert!(load_styles(&dir).is_err());
    fs::remove_dir_all(dir).unwrap();

    let dir = temp_dir("nested");
    let nested = r#"{"style_ttl":{"dims":[1,1,2],"data":[[[0.25,0.5]]]},"style_dp":{"dims":[1,1,2],"data":[[[0.5,0.75]]]}}"#;
    for voice in ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"] {
        fs::write(dir.join("voice_styles").join(format!("{voice}.json")), nested).unwrap();
    }
    let style = &load_styles(&dir).unwrap()["F1"];
    assert_eq!(style.ttl, vec![0.25, 0.5]);
    assert_eq!(style.dp, vec![0.5, 0.75]);
    fs::remove_dir_all(dir).unwrap();
}
