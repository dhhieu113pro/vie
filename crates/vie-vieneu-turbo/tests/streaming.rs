use std::path::{Path, PathBuf};

use vie_vieneu_turbo::{load_voice_pack, synthesize, Inventory, Opts, OrtEnv, TurboStreamSession};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn streams_matching_pcm_and_recovers_after_sink_error() {
    let root = repo_root();
    if std::env::var_os("ORT_DYLIB_PATH").is_none() {
        std::env::set_var("ORT_DYLIB_PATH", vieneu_platform::ort_dylib_path(&root));
    }
    if std::env::var_os("SEA_G2P_LIB").is_none() {
        std::env::set_var("SEA_G2P_LIB", vieneu_platform::sea_g2p_dylib_path(&root));
    }
    let ort = OrtEnv::from_env().unwrap().with_cpu_threads(4);
    let inventory = || Inventory::from_models_dir(&root.join("models/vieneu_turbo")).unwrap();
    let voice = || load_voice_pack(&root.join("models/voices/minh_quan_pro")).unwrap();
    let opts = Opts {
        dict_path: root.join("models/sea_g2p.bin"),
        codec_dir: root.join("models/moss_onnx"),
        max_frames: 5,
    };
    let text = "Hôm nay trời đẹp, chúng ta cùng đi dạo nhé.";
    let expected = synthesize(text, voice(), &opts, &ort, &inventory()).unwrap();
    let voice = voice();
    let mut stream = TurboStreamSession::load(inventory(), opts, &ort).unwrap();

    let error = stream
        .synthesize(text, &voice, |pcm| {
            assert_eq!(pcm.len(), 4 * 3840);
            Err("stop".to_owned())
        })
        .unwrap_err();
    assert_eq!(error, "stop");

    let mut actual = Vec::new();
    let mut lengths = Vec::new();
    stream
        .synthesize(text, &voice, |pcm| {
            lengths.push(pcm.len());
            actual.extend_from_slice(pcm);
            Ok(())
        })
        .unwrap();
    assert_eq!(lengths, [4 * 3840, 3840]);
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 1e-4, "{a} differs from {b}");
    }
}
